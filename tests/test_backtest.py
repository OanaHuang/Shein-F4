"""Only synthetic end-to-end backtests and preparation authorization checks."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
import subprocess
from unittest.mock import patch

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import f4.backtest as backtest
import f4.common as common
from f4.backtest import _official_scorer_path, run_backtest
from f4.features import SHARED_COLUMNS
from f4.metrics import score_predictions
from f4.models import load_model
from f4.safety import TrainingNotAuthorizedError
from f4.splits import make_splits


def synthetic_project(root, *, future_unavailable_target=1_000_000):
    rows = [
        ("2026-08-01", "2026-08-02"), ("2026-08-02", "2026-08-03"),
        ("2026-08-03", "2026-08-06"), ("2026-08-04", "2026-08-08"),
        ("2026-08-05", "2026-08-12"), ("2026-08-08", "2026-08-30"),
        ("2026-08-09", "2026-08-11"), ("2026-08-12", "2026-08-15"),
        ("2026-08-13", "2026-08-16"), ("2026-08-14", "2026-08-17"),
    ]
    rows[1] = ("2026-08-02", "2026-08-20")
    source = pd.DataFrame("KNOWN", index=range(len(rows)), columns=SHARED_COLUMNS)
    source["pkg_no"] = [f"SMOKE_{index:04d}" for index in range(len(rows))]
    source["pkg_goods_cnt"], source["weight"] = 1.0, 0.5
    source["issue_time"] = pd.to_datetime([row[0] for row in rows])
    source["sign_time"] = pd.to_datetime([row[1] for row in rows])
    source["pay_time"] = source["issue_time"] - pd.Timedelta(hours=1)
    source["y_total_hours"] = (source["sign_time"] - source["pay_time"]).dt.total_seconds() / 3600
    source.loc[1, 'y_total_hours'] = future_unavailable_target
    source["lgs_company_nm"] = ["A", "B"] * 5
    extra = source.iloc[[0]].copy()
    extra['pkg_no'] = 'SMOKE_C_EXTRA_FIT'
    extra['issue_time'] = pd.Timestamp('2026-08-02')
    extra['pay_time'] = pd.Timestamp('2026-08-01 23:00:00')
    extra['sign_time'] = pd.Timestamp('2026-08-07')
    extra['y_total_hours'] = 121.0
    source = pd.concat([source, extra], ignore_index=True)
    data_dir = root / "data"
    data_dir.mkdir()
    source.to_parquet(data_dir / "train.parquet", index=False)
    splits = {"split_id": "smoke_split", "holdout": {"F": "2026-08-04", "E": "2026-08-06", "C": "2026-08-12", "H_days": 2},
              "development": [{"name": "dev_1", "F": "2026-08-03", "E": "2026-08-05", "C": "2026-08-08", "H_days": 2}]}
    split_path = root / "splits.yaml"
    split_path.write_text(yaml.safe_dump(splits))
    make_splits(data_dir, split_path, root / "artifacts/splits", root / "reports/splits/smoke_split.json")
    return {"experiment": "NGBOOST", "protocol": "asof_backtest", "data_dir": str(data_dir),
            "splits": str(split_path), "artifacts_base": str(root / "artifacts"),
            "report_base": str(root / "reports"), "output_base": str(root / "outputs"),
            "ngboost": {"include_right_censored": True},
            "model": {"n_estimators": 3, "n_jobs": 1, "min_samples_leaf": 1, "minibatch_frac": 1.0},
            "execution": {"stage": "preparation", "allow_real_training": False}}


def deployment_c_config(root, original):
    from f4.common import sha256_file
    old = yaml.safe_load(Path(original['splits']).read_text())
    updated = deepcopy(old)
    updated.update(split_id='smoke_deploy_C', protocol='asof_deploy_C_v1',
                   reference={'split_id': old['split_id'],
                              'report': str(root / 'reports/splits' / f"{old['split_id']}.json"),
                              'report_sha256': sha256_file(root / 'reports/splits' / f"{old['split_id']}.json"),
                              'artifacts': str(root / 'artifacts/splits' / old['split_id'])})
    for fold in [*updated['development'], updated['holdout']]:
        fold.update(model_fit_time=fold['C'], fit_label_cutoff=fold['C'], cal_label_cutoff=fold['C'])
    path = root / 'splits_deploy_C.yaml'
    path.write_text(yaml.safe_dump(updated))
    make_splits(Path(original['data_dir']), path, root / 'artifacts/splits',
                root / 'reports/splits/smoke_deploy_C.json')
    candidate = deepcopy(original)
    candidate.update(protocol='asof_deploy_C_v1', splits=str(path))
    return candidate


def synthetic_score(truth, predictions):
    return score_predictions(truth, predictions)[0], 'synthetic-scorer'


class BacktestSmokeTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(backtest, '_official_scorer_path'))
        self.enterContext(patch.object(backtest, '_official_score', side_effect=synthetic_score))

    def test_ngboost_keeps_frozen_keys_and_passes_time_bounds(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            original = synthetic_project(root)
            config = deployment_c_config(root, original)
            expected_fit = ["SMOKE_0000", "SMOKE_C_EXTRA_FIT", "SMOKE_0001"]
            expected_encoder = expected_fit[:2]

            def inspect_fit(model, matrix, lower, upper, *, pkg_ids, encoder_fit_ids_sha256):
                from f4.features import pkg_ids_sha256

                self.assertEqual(pkg_ids.tolist(), expected_fit)
                self.assertEqual(lower.tolist(), [25., 121., 145.])
                self.assertEqual(upper.tolist(), [25., 121., float("inf")])
                self.assertEqual(encoder_fit_ids_sha256, pkg_ids_sha256(expected_encoder))
                self.assertEqual(matrix.attrs["feature_fit_ids_sha256"], encoder_fit_ids_sha256)
                model.training_ids_sha256_ = matrix.attrs["pkg_ids_sha256"]
                return model

            with patch.object(backtest.NGBoostSurvivalModel, "fit", autospec=True, side_effect=inspect_fit), \
                    patch.object(backtest.NGBoostSurvivalModel, "predict", autospec=True,
                                 side_effect=lambda model, matrix: [24.] * len(matrix)):
                run = run_backtest(config, "dev_1", "SMOKE_CENSORED", synthetic=True)
            source = run["source"]
            self.assertEqual(source["times"]["model_fit_time"], "2026-08-08T00:00:00")
            reference = json.loads((root / "reports/splits/smoke_split.json").read_text())
            for phase in ("cal", "eval"):
                self.assertEqual(source["cohort_keys"][phase]["file_sha256"],
                                 reference["folds"]["dev_1"]["artifacts"][phase]["file_sha256"])
            self.assertEqual(run["ngboost_training"]["exact_n"], 2)
            self.assertEqual(run["ngboost_training"]["right_censored_n"], 1)
            self.assertEqual(run["ngboost_training"]["training_n"], 3)
            self.assertEqual(run["evaluation_diagnostics"],
                             {"MAE": 265., "mean_pred_hours": 24., "severe_rate": 1.})
            censored = source["cohort_keys"]["ngboost_censored_fit"]
            self.assertEqual(pd.read_parquet(censored["path"])["pkg_no"].tolist(), ["SMOKE_0001"])

    def test_unavailable_target_does_not_change_ngboost_predictions(self):
        predictions = []
        for poison in [-9999.0, 9999999.0]:
            with TemporaryDirectory() as directory:
                root = Path(directory)
                config = deployment_c_config(root, synthetic_project(root, future_unavailable_target=poison))
                result = run_backtest(config, 'dev_1', 'SMOKE_C_POISON', synthetic=True)
                self.assertEqual(result['cohort_n']['fit'], 2)
                self.assertEqual(result['ngboost_training']['right_censored_n'], 1)
                predictions.append(pd.read_csv(result['predictions']['path']))
        pd.testing.assert_frame_equal(predictions[0], predictions[1])

    def test_protocol_mismatch_is_rejected_before_label_read(self):
        import f4.backtest as implementation
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = deployment_c_config(root, synthetic_project(root))
            config['splits'] = str(root / 'splits.yaml')
            reads = []
            original = pd.read_parquet

            def reader(*args, **kwargs):
                reads.append(kwargs.get('columns', []))
                return original(*args, **kwargs)

            with patch.object(implementation.pd, 'read_parquet', side_effect=reader):
                with self.assertRaisesRegex(ValueError, 'protocol does not match'):
                    run_backtest(config, 'dev_1', 'SMOKE_PROTOCOL_MISMATCH', synthetic=True)
            self.assertFalse(any('sign_time' in columns or 'y_total_hours' in columns for columns in reads))
        with patch.object(implementation.pd, 'read_parquet') as read:
            with self.assertRaisesRegex(ValueError, 'deployment-C protocol'):
                run_backtest({'protocol': 'unknown', 'experiment': 'NGBOOST'}, 'dev_1',
                             'SMOKE_UNKNOWN_PROTOCOL', synthetic=True)
            read.assert_not_called()

    def test_deployment_reference_changes_rejected_by_backtest_and_cli_before_labels(self):
        import f4.backtest as implementation
        from f4.common import sha256_file
        specification = importlib.util.spec_from_file_location('f4_backtest_reference_test', ROOT / 'scripts/backtest.py')
        cli = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(cli)
        for mutation in ['report', 'old_fit', 'inherited_cal']:
            with self.subTest(mutation=mutation), TemporaryDirectory() as directory:
                root = Path(directory)
                config = deployment_c_config(root, synthetic_project(root))
                pd.DataFrame({'pkg_no': pd.Series(dtype='string')}).to_parquet(
                    Path(config['data_dir']) / 'test.parquet', index=False)
                if mutation == 'report':
                    changed = root / 'reports/splits/smoke_split.json'
                elif mutation == 'old_fit':
                    changed = root / 'artifacts/splits/smoke_split/dev_1/fit_ids.parquet'
                else:
                    changed = root / 'artifacts/splits/smoke_deploy_C/dev_1/cal_ids.parquet'
                changed.write_bytes(changed.read_bytes() + b'\n')
                if mutation == 'inherited_cal':
                    # Even a self-consistent new report cannot redefine a cohort
                    # that the protocol pins byte-for-byte to the old split.
                    report_path = root / 'reports/splits/smoke_deploy_C.json'
                    report = json.loads(report_path.read_text())
                    report['folds']['dev_1']['artifacts']['cal']['file_sha256'] = sha256_file(changed)
                    report_path.write_text(json.dumps(report))
                reads = []
                original = pd.read_parquet

                def reader(*args, **kwargs):
                    reads.append(kwargs.get('columns', []))
                    return original(*args, **kwargs)

                with patch.object(implementation.pd, 'read_parquet', side_effect=reader):
                    with self.assertRaisesRegex(ValueError, '[Rr]eference'):
                        implementation._prepare_inputs(config, 'dev_1', synthetic=True)
                    path = root / 'preflight.yaml'
                    path.write_text(yaml.safe_dump(config))
                    arguments = ['backtest.py', '--config', str(path), '--dry-run', '--fold', 'dev_1',
                                 '--run-id', 'SMOKE_REFERENCE_PREFLIGHT']
                    with patch.object(sys, 'argv', arguments), patch.object(cli, 'atomic_write_json') as write:
                        with self.assertRaisesRegex(ValueError, '[Rr]eference'):
                            cli.main()
                        write.assert_not_called()
                self.assertFalse(any('sign_time' in columns or 'y_total_hours' in columns for columns in reads))

    def test_cli_rejects_training_with_preparation_config(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'preparation.yaml'
            path.write_text(yaml.safe_dump({'experiment': 'NGBOOST', 'data_dir': '/does/not/exist',
                'execution': {'stage': 'preparation', 'allow_real_training': False}}))
            result = subprocess.run([sys.executable, str(ROOT / 'scripts/backtest.py'),
                                     '--config', str(path), '--execute-training',
                                     '--run-id', 'FORBIDDEN_SMOKE_CLI'],
                                    cwd=ROOT, text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('TrainingNotAuthorizedError', result.stderr)
            self.assertFalse((ROOT / 'reports/runs/FORBIDDEN_SMOKE_CLI').exists())

    def test_real_training_is_blocked_before_data_access(self):
        config = {"experiment": "NGBOOST", "data_dir": "/does/not/exist",
                  "execution": {"stage": "preparation", "allow_real_training": False}}
        with self.assertRaises(TrainingNotAuthorizedError):
            run_backtest(config, "dev_1", "forbidden")
        with self.assertRaises(TrainingNotAuthorizedError):
            run_backtest(config, "dev_1", "forbidden", execute_training=True)
        config["execution"]["stage"] = "training"
        with self.assertRaises(TrainingNotAuthorizedError):
            run_backtest(config, "dev_1", "forbidden", execute_training=True)

    def test_ngboost_end_to_end_and_no_overwrite(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = deployment_c_config(root, synthetic_project(root))
            run_id = "SMOKE_NGBOOST_DEV_1"
            result = run_backtest(config, "dev_1", run_id, synthetic=True)
            self.assertEqual(result["status"], "complete")
            self.assertTrue(result["synthetic"])
            self.assertTrue(result["not_competition_result"])
            self.assertEqual(result["metrics"], result["official_metrics"])
            prediction = pd.read_csv(result["predictions"]["path"], dtype={"pkg_no": "string"})
            self.assertEqual(prediction["pkg_no"].tolist(), ["SMOKE_0005", "SMOKE_0006"])
            self.assertEqual(prediction.columns.tolist(), ["pkg_no", "pred_hours"])
            self.assertTrue((prediction["pred_hours"] > 0).all())
            manifest = json.loads((root / "reports/runs" / run_id / "run_manifest.json").read_text())
            self.assertEqual(manifest['source_at_start']['snapshot_sha256'],
                             manifest['source_at_finish']['snapshot_sha256'])
            self.assertEqual(manifest['code_files_sha256']['censoring.py'],
                             manifest['source_at_start']['files_sha256']['src/f4/censoring.py'])
            self.assertEqual(set(manifest["artifacts"]), {"model", "encoder"})
            model = load_model(result["artifacts"]["model"]["path"])
            self.assertEqual(model.training_rows_, 3)
            with self.assertRaises(FileExistsError):
                run_backtest(config, "dev_1", run_id, synthetic=True)

    def test_smoke_flag_does_not_authorize_real_keys_or_large_models(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = deployment_c_config(root, synthetic_project(root))
            path = Path(config["data_dir"]) / "train.parquet"
            source = pd.read_parquet(path)
            source.loc[0, "pkg_no"] = "REAL_0000"
            source.to_parquet(path, index=False)
            with self.assertRaisesRegex(TrainingNotAuthorizedError, "SMOKE_"):
                run_backtest(config, "dev_1", "bad_keys", synthetic=True)
            large = pd.concat([source.iloc[[0]]] * 201, ignore_index=True)
            large["pkg_no"] = [f"SMOKE_{index:04d}" for index in range(len(large))]
            large.to_parquet(path, index=False)
            with self.assertRaisesRegex(TrainingNotAuthorizedError, "200 total input rows"):
                run_backtest(config, "dev_1", "large_input", synthetic=True)
            model_config = deepcopy(config)
            model_config["model"]["n_estimators"] = 6
            with self.assertRaisesRegex(TrainingNotAuthorizedError, "five rounds"):
                run_backtest(model_config, "dev_1", "large_model", synthetic=True)
            model_config["model"].update(n_estimators=5, num_iterations=800)
            with self.assertRaisesRegex(ValueError, "Unsupported NGBoost"):
                run_backtest(model_config, "dev_1", "alias_bypass", synthetic=True)
            with self.assertRaisesRegex(TrainingNotAuthorizedError, "holdout"):
                run_backtest(config, "holdout", "holdout_smoke", synthetic=True)

    def test_backtest_rejects_an_exact_only_config_before_training(self):
        config = {'experiment': 'NGBOOST', 'protocol': 'asof_deploy_C_v1',
                  'ngboost': {'include_right_censored': False}}
        with patch.object(backtest, '_prepare_inputs') as prepare:
            with self.assertRaisesRegex(ValueError, 'include_right_censored: true'):
                run_backtest(config, 'dev_1', 'SMOKE_EXACT_ONLY', synthetic=True)
            prepare.assert_not_called()

    def test_missing_official_scorer_does_not_start_training(self):
        config = {'experiment': 'NGBOOST', 'protocol': 'asof_deploy_C_v1',
                  'ngboost': {'include_right_censored': True}, 'model': {'n_estimators': 3}}
        with TemporaryDirectory() as directory, patch.object(backtest, 'PROJECT_ROOT', Path(directory)), \
                patch.object(backtest, '_official_scorer_path', _official_scorer_path), \
                patch.object(backtest, '_prepare_inputs') as prepare:
            with self.assertRaisesRegex(FileNotFoundError, 'verify_archive.py --extract'):
                run_backtest(config, 'dev_1', 'SMOKE_NO_SCORER', synthetic=True)
            prepare.assert_not_called()

    def test_source_drift_after_scoring_invalidates_completed_backtest(self):
        import f4.backtest as implementation
        original_score = implementation.score_predictions
        baseline_hashes, _ = common.source_snapshot()
        changed = [False]

        def observed_source():
            hashes = dict(baseline_hashes)
            if changed[0]:
                hashes['src/f4/models.py'] = '0' * 64
            return hashes, common.configuration_hash(hashes)

        def score_then_drift(*args, **kwargs):
            result = original_score(*args, **kwargs)
            changed[0] = True
            return result

        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = deployment_c_config(root, synthetic_project(root))
            with patch.object(common, 'source_snapshot', side_effect=observed_source), \
                    patch.object(implementation, 'score_predictions', side_effect=score_then_drift):
                with self.assertRaises(common.ExecutionInvalidatedError):
                    run_backtest(config, 'dev_1', 'SMOKE_SOURCE_DRIFT', synthetic=True)
            manifest = json.loads((root / 'reports/runs/SMOKE_SOURCE_DRIFT/run_manifest.json').read_text())
            self.assertEqual(manifest['status'], 'invalidated')
            self.assertEqual(manifest['failure_kind'], 'execution_snapshot_changed')
            self.assertNotEqual(manifest['source_at_start']['snapshot_sha256'],
                                manifest['source_at_finish']['snapshot_sha256'])


if __name__ == "__main__":
    unittest.main()
