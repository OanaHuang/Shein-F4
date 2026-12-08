#!/usr/bin/env python3
"""Watch an already-running project pip process, then verify its environment."""

from __future__ import annotations

import argparse
from datetime import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/environment_check.json"
PACKAGES = {
    "ngboost": "ngboost",
    "numpy": "numpy",
    "pandas": "pandas",
    "pyarrow": "pyarrow",
    "PyYAML": "yaml",
    "scikit-learn": "sklearn",
    "scipy": "scipy",
    "threadpoolctl": "threadpoolctl",
}


def timestamp() -> str:
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def save(report: dict) -> None:
    report["checked_at"] = timestamp()
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    pending = REPORT.with_suffix(".json.tmp")
    pending.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    pending.replace(REPORT)


def is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def wheel_progress() -> list[dict]:
    result = []
    for directory in Path(tempfile.gettempdir()).glob("pip-unpack-*"):
        for wheel in directory.glob("*.whl"):
            try:
                result.append({"file": wheel.name, "downloaded_bytes": wheel.stat().st_size})
            except FileNotFoundError:
                pass
    return sorted(result, key=lambda item: item["file"])


def run_check(code: str, timeout: int = 60) -> dict:
    try:
        process = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT,
            text=True, capture_output=True, timeout=timeout,
        )
        return {
            "passed": process.returncode == 0,
            "returncode": process.returncode,
            "stdout": process.stdout[-6000:],
            "stderr": process.stderr[-6000:],
        }
    except subprocess.TimeoutExpired:
        return {"passed": False, "error": f"check timed out after {timeout}s"}


def verify(report: dict) -> None:
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    report["packages"] = versions
    report["pip_process_running"] = False
    checks = {}
    for package, module in PACKAGES.items():
        checks[package] = run_check(
            f"import importlib; m=importlib.import_module({module!r}); "
            "print(getattr(m, '__version__', 'imported'))"
        )
    report["import_checks"] = checks
    report["imports_verified"] = all(check["passed"] for check in checks.values())
    report["ngboost_training_check"] = run_check("""
import json
import numpy as np
from ngboost import NGBSurvival
from ngboost.distns import LogNormal
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

rng = np.random.default_rng(2026)
x = rng.normal(size=(100, 4)).astype(np.float32)
y = 10 + 2 * x[:, 0] + rng.random(100)
censor = (np.arange(len(y)) % 4 == 0)
model = NGBSurvival(Dist=LogNormal, Base=DecisionTreeRegressor(max_depth=3),
                    n_estimators=5, random_state=2026, verbose=False)
with threadpool_limits(limits=1):
    model.fit(x, T=y, E=(~censor).astype(np.uint8))
    distribution = model.pred_dist(x[:5])
    q90 = distribution.ppf(0.90)
    q97 = distribution.ppf(0.97)
assert q90.shape == q97.shape == (5,)
assert np.isfinite(q90).all() and np.isfinite(q97).all()
assert (q90 > 0).all() and (q97 >= q90).all()
print(json.dumps({'rows': 100, 'censored_rows': int(censor.sum()), 'rounds': 5,
                  'purpose': 'synthetic environment check; no F4 data used'}))
""")
    report["ngboost_training_verified"] = report["ngboost_training_check"]["passed"]
    dependency_check = subprocess.run(
        [sys.executable, "-m", "pip", "check"], cwd=ROOT,
        text=True, capture_output=True, timeout=60,
    )
    report["dependency_check"] = {
        "passed": dependency_check.returncode == 0,
        "stdout": dependency_check.stdout,
        "stderr": dependency_check.stderr,
    }
    if not all(versions.values()):
        report["status"] = "installation_incomplete"
    elif report["imports_verified"] and report["ngboost_training_verified"] and report["dependency_check"]["passed"]:
        report["status"] = "ready"
    else:
        report["status"] = "installed_with_runtime_errors"
    save(report)
    print(f"{timestamp()} verification complete: {report['status']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pip-pid", required=True, type=int)
    arguments = parser.parse_args()
    report = {
        "started_at": timestamp(),
        "status": "installing",
        "python": sys.version,
        "python_executable": sys.executable,
        "architecture": platform.machine(),
        "venv": sys.prefix,
        "installation_scope": "project virtual environment only",
        "pip_pid": arguments.pip_pid,
        "monitor_pid": os.getpid(),
        "monitor_log": "reports/environment_install.log",
        "pip_exit_code": None,
        "pip_exit_code_note": "This monitor cannot read the exit code of an existing pip process.",
        "imports_verified": False,
        "ngboost_training_verified": False,
    }
    try:
        while is_running(arguments.pip_pid):
            report["pip_process_running"] = True
            report["wheel_progress"] = wheel_progress()
            save(report)
            print(f"{timestamp()} pip pid={arguments.pip_pid}; wheels={report['wheel_progress']}", flush=True)
            time.sleep(30)
        verify(report)
    except Exception as exc:
        report["status"] = "monitor_error"
        report["error"] = f"{type(exc).__name__}: {exc}"
        save(report)
        raise


if __name__ == "__main__":
    main()
