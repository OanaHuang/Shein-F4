# SHEIN F4 包裹时效预测

用带右删失的 NGBoost 生存回归预测从付款到签收的总小时数。模型只使用订单流入仓库时可用的字段。根据预测的对数正态时效分布，取 `max(Q90, Q97 - 24)` 作为承诺时效。

提交模型为 `local_deployC_ngboost_dev2_censored_v1`。训练采用 2026 年 9 月 2 日的标签截止时点、250 轮和随机种子 2026。截止前已签收的包裹使用精确标签，其余入选包裹只使用从付款到标签截止的小时数下界。训练参数见 [模型配置](configs/training/deploy_C_ngboost_censored.yaml)。

## 安装

从仓库根目录运行。提交文件在 macOS arm64、Python 3.13.7、NGBoost 0.5.11 下生成，依赖版本见锁定文件。

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock.txt
```

## 生成测试集预测

从 [官方 F4 资料包](https://imupd-public.sheincorp.cn/d/external-contents/F4.zip) 取得 `test_202609.csv`。将已保存的提交模型和配套编码器放入 `artifacts/runs/local_deployC_ngboost_dev2_censored_v1/`，文件名分别为 `model.pkl` 和 `encoder.pkl`。请使用可信的本地权重文件。模型权重、题包、预测和本地运行报告由各自的本地目录保存。

```bash
python scripts/export_submission.py \
  --run-id local_deployC_ngboost_dev2_censored_v1 \
  --test-source /path/to/test_202609.csv \
  --output outputs/submission/test_predictions.csv \
  --audit-dir reports/submission/reproduced

python scripts/validate_submission.py \
  --pred outputs/submission/test_predictions.csv \
  --items /path/to/test_202609.csv \
  --report reports/submission/reproduced/format_check.json
```

输出为 `pkg_no,pred_hours` 两列。原提交文件覆盖 911,415 个包裹，SHA-256 为 `5c01eca35ffccd2f9a997c8a228ef0649a3d6200bd69feefe84ac49091ae2594`。

## 按提交配置重新训练

在新检出目录运行以下命令。下载脚本也支持使用事先放在 `data/raw/F4.zip` 的原包，并从中提取 SHEIN 提供的官方评分脚本。

```bash
bash scripts/download_official.sh
python scripts/prepare_data.py
python scripts/make_splits.py --config configs/splits.yaml
```

每次生成切分报告时，报告会记录当前目录和时间。以下步骤把新报告的摘要写入本次运行使用的配置副本，保留原有窗口和参数。构建切分时仍会核对原校准、评估和留后包裹键。

```bash
python - <<'PY'
from hashlib import file_digest
from pathlib import Path

import yaml

configuration_dir = Path("reports/reproduction")
configuration_dir.mkdir(parents=True, exist_ok=True)
split = yaml.safe_load(Path("configs/splits_deploy_C.yaml").read_text())
with Path(split["reference"]["report"]).open("rb") as report:
    split["reference"]["report_sha256"] = file_digest(report, "sha256").hexdigest()

split_path = configuration_dir / "splits_deploy_C.yaml"
split_path.write_text(yaml.safe_dump(split, sort_keys=False))
training = yaml.safe_load(Path("configs/training/deploy_C_ngboost_censored.yaml").read_text())
training["splits"] = split_path.as_posix()
training["execution"].update(stage="training", allow_real_training=True)
(configuration_dir / "training.yaml").write_text(yaml.safe_dump(training, sort_keys=False))
PY

python scripts/make_splits.py --config reports/reproduction/splits_deploy_C.yaml
python scripts/backtest.py --config reports/reproduction/training.yaml \
  --fold dev_2 --run-id ngboost_dev2_reproduction --execute-training
```

重训模型及编码器保存在 `artifacts/runs/ngboost_dev2_reproduction/`。使用新运行编号重复测试集预测步骤，复核该次运行的结果和摘要。

## 检查

```bash
python scripts/smoke_test.py
```

数据及官方评分脚本来自 SHEIN F4 资料包，按 [赛事规则](https://careers.shein.cn/ai-challenge) 使用。
