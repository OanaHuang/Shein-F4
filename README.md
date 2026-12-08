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

## 代码导读

| 文件 | 作用 |
| --- | --- |
| `src/f4/features.py` | 限定预测时可用的字段，构建特征并保存类别编码规则 |
| `src/f4/censoring.py` | 按标签截止时间构建精确标签和右删失标签 |
| `src/f4/ngboost_model.py` | 实现 NGBoost 生存回归、分位数预测与承诺时效计算 |
| `src/f4/splits.py` | 按时间窗口生成训练、校准、验证和留出样本 |
| `src/f4/backtest.py` | 组织数据读取、训练和离线评分流程 |
| `src/f4/metrics.py` | 计算 A/B 指标及承运商分组诊断 |
| `scripts/export_submission.py` | 加载模型及配套编码器，生成测试集预测文件 |
| `scripts/validate_submission.py` | 检查提交文件的列名、包裹编号覆盖和预测值有效性 |

训练参数见 `configs/training/deploy_C_ngboost_censored.yaml`，时间窗口及标签截止时间见 `configs/splits_deploy_C.yaml`。

## 建模流程说明

### 1. 预测目标与可用信息

预测目标是包裹从付款到签收的总小时数：

`总时效（小时）= (sign_time - pay_time) 的秒数 / 3600`

预测发生在 `issue_time`，因此模型仅使用该时点已经可获得的信息。签收时间用于构建训练标签，不作为输入特征。

特征模块从训练集与测试集共有的 23 个字段中生成 67 项基础特征，再在模型内部对类别特征进行独热编码。基础特征包括重量、商品件数、付款与流入时间特征、已耗时，以及物流渠道、承运商和线路等类别信息。

`pkg_no` 用于样本关联和结果校验，`shpp_post_no` 不进入模型。类别字典只在精确标签训练样本上拟合，预测时区分未见类别和缺失值。

### 2. 右删失处理

在历史截止时点，部分包裹已经签收，可以获得完整时效；另外一些包裹尚未签收，只能确定其总时效至少达到当前已等待的时长。

本方案分别构造：

- **精确标签**：截止前已签收，使用真实总时效。
- **右删失标签**：截止时尚未签收，使用“标签截止时间减付款时间”作为总时效下界，上界为正无穷。

这样可以利用尚未完成履约的包裹信息，同时避免把未来签收时刻作为当时已知的标签。

### 3. 承诺时效生成

模型使用对数正态分布的 NGBoost 生存回归，预测每个包裹的时效分布，再提取第 90 和第 97 百分位数。

基础承诺规则为：

`T = max(Q90, Q97 - 24)`

其中，`Q90` 用于覆盖较高比例的正常履约情况，`Q97 - 24` 用于控制实际时效超过承诺时效 24 小时以上的尾部风险。

这条规则依据模型估计的分布生成承诺。实际准时率和严重超时率仍需通过验证集及承运商分组结果检查。

## 评分口径与结果解读

项目主要关注赛事 A 指标，数值越低越好。代码中的计算关系为：

`B = ME + 准时率罚分`

`A = ME + 准时率罚分 + 严重超时罚分`

其中：

- `ME` 是平均承诺时效与平均真实时效之差的绝对值，不是逐包裹的 MAE。
- 准时率罚分按承运商分别计算，低于 90% 的部分计罚。
- 严重超时指真实时效比承诺时效多出超过 24 小时，按承运商计算，比例超过 3% 的部分计罚。

因此，整体严重超时率低于 3%，仍可能存在部分承运商触发罚分。查看结果时，应同时关注 A、平均承诺时效、MAE 和各承运商的履约情况。

较长的承诺时效可能降低超时罚分，但也会增加用户等待预期。方案效果应结合这些指标解释，不能仅凭某一项指标判断全面优劣。

本地验证与留出集结果用于方案比较。其中，留出集曾参与 250 轮与 300 轮模型的比较，该用途应在报告中披露；正式测试成绩以主办方评分为准。

## 提交文件校验说明

预测文件采用 `pkg_no,pred_hours` 两列，`pred_hours` 的单位为小时。

提交前运行校验脚本，确认：

- 包裹编号与测试集完全对应，没有遗漏、额外编号或重复编号。
- 预测值均为有限的正数。
- 输出列名和顺序符合提交要求。

格式校验用于确认文件可提交，不代表已经取得测试集评分。SHA-256 摘要用于核对文件是否一致，不代表预测质量。

## 检查

```bash
python scripts/smoke_test.py
```

数据及官方评分脚本来自 SHEIN F4 资料包，按 [赛事规则](https://careers.shein.cn/ai-challenge) 使用。
