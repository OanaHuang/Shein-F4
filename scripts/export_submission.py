"""Export official F4 test predictions from the selected NGBoost model."""

import argparse
from collections import Counter
from importlib.metadata import version
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import pandas as pd

from f4.backtest import _official_score, _safe_id
from f4.common import atomic_write_json, execution_environment, project_path, sha256_file, timestamp
from f4.data import EXPECTED_ROWS, _normalize
from f4.features import FeatureBuilder, SHARED_COLUMNS, pkg_ids_sha256, validate_pkg_ids
from f4.metrics import prediction_diagnostics, read_prediction_csv, score_predictions, validate_predictions
from f4.models import load_model
from f4.ngboost_model import NGBoostSurvivalModel, PREDICTION_BATCH_ROWS
from f4.splits import _key_digest


SELECTED_RUN = 'local_deployC_ngboost_dev2_censored_v1'
SELECTED_ARTIFACTS = {
    'model': '40342021ebfa7a83a1536e4c9d2163e79d4cd02bd15ba1f3e440025749576e96',
    'encoder': 'f9567efa973fce284abc3b5bd64b646cf4a71484d9533aa758ed1b86c5aed9dd',
}
SELECTED_MANIFEST_SHA256 = 'bdc4478cff02945fd577f79d26ece8689a4714a914bb24cddc6318dd7e029595'
OFFICIAL_TEST_SHA256 = 'f2280f016543dbbd61b42c9752b197d2115989fba0d413e5f914f564a2b8aed4'
SUBMITTED_CSV_SHA256 = '5c01eca35ffccd2f9a997c8a228ef0649a3d6200bd69feefe84ac49091ae2594'
INFERENCE_PACKAGES = {
    'ngboost': '0.5.11',
    'numpy': '2.5.5',
    'pandas': '2.3.3',
    'scikit-learn': '1.9.1',
    'scipy': '1.18.1',
    'threadpoolctl': '3.8.0',
}


def checked_file(path, sha256):
    if sha256_file(path) != sha256:
        raise ValueError(f'File digest differs from the recorded source: {path}')
    return path


def read_manifest(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_checkpoint(run_id):
    _safe_id(run_id, 'run ID')
    manifest_path = ROOT / 'reports/runs' / run_id / 'run_manifest.json'
    run = run_sha = None
    if run_id == SELECTED_RUN:
        # The original checkpoint can be used without the historical training workspace.
        artifacts = SELECTED_ARTIFACTS
        if manifest_path.is_file():
            run = read_manifest(checked_file(manifest_path, SELECTED_MANIFEST_SHA256))
            run_sha = SELECTED_MANIFEST_SHA256
    else:
        run = read_manifest(manifest_path)
        run_sha = sha256_file(manifest_path)
        if (run['run_id'] != run_id or run['status'] != 'complete' or run['synthetic']
                or run['experiment'] != 'NGBOOST' or run['fold'] != 'dev_2'
                or run['ngboost_training']['right_censored_n'] <= 0
                or set(run['artifacts']) != {'model', 'encoder'}):
            raise ValueError('Expected a completed dev_2 NGBoost right-censored training run')
        artifacts = {name: entry['sha256'] for name, entry in run['artifacts'].items()}

    if run:
        recorded = run['source_at_finish']['environment']['packages']
        if any(recorded[name] != INFERENCE_PACKAGES[name] for name in recorded.keys() & INFERENCE_PACKAGES):
            raise ValueError('Checkpoint was trained with different inference package versions')
    directory = ROOT / 'artifacts/runs' / run_id
    # Only use the locked original files or a checkpoint trained locally from source.
    model, encoder = (load_model(checked_file(directory / f'{name}.pkl', artifacts[name]))
                      for name in ('model', 'encoder'))
    if not isinstance(model, NGBoostSurvivalModel) or not isinstance(encoder, FeatureBuilder):
        raise ValueError('Checkpoint must contain an NGBoost model and a fitted F4 encoder')
    if model.params != NGBoostSurvivalModel().params:
        raise ValueError('Checkpoint does not use the selected NGBoost parameters')
    if (model.feature_fit_ids_sha256_ != encoder.fit_ids_sha256_
            or model.feature_encoder_sha256_ != encoder.encoder_sha256_):
        raise ValueError('Model and encoder do not match')
    if run and (model.training_ids_sha256_ != run['model_fit_ids_sha256']
                or encoder.fit_ids_sha256_ != run['ngboost_training']['encoder_fit_ids_sha256']
                or model.training_rows_ != run['ngboost_training']['training_n']):
        raise ValueError('Model and encoder do not match their recorded fitting cohort')
    return run, model, encoder, artifacts, run_sha


def frozen_keys(path, entry):
    frame = pd.read_parquet(checked_file(path, entry['file_sha256']), columns=['pkg_no'], use_threads=False)
    validate_pkg_ids(frame['pkg_no'], entry['n'], path.name)
    if _key_digest(frame) != entry['keys_sha256']:
        raise ValueError(f'Frozen key contents differ from the recorded cohort: {path}')
    return frame


def assess_holdout(run, model, encoder, core, audit_dir):
    source = run['source']
    train = checked_file(core / 'train.parquet', source['train_parquet_sha256'])
    split_id = _safe_id(source['split_id'], 'split ID')
    split = read_manifest(checked_file(ROOT / 'reports/splits' / f'{split_id}.json', source['split_report_sha256']))
    if split['status'] != 'complete' or not split['holdout_isolation_checked']:
        raise ValueError('Expected a complete frozen split with checked holdout isolation')
    split_dir = ROOT / 'artifacts/splits' / split_id
    holdout = frozen_keys(split_dir / 'holdout_ids.parquet', split['holdout'])
    verified_keys = {}
    for phase, entry in source['cohort_keys'].items():
        path = (ROOT / 'artifacts/runs' / run['run_id'] / f'{phase}_ids.parquet' if phase == 'ngboost_censored_fit'
                else split_dir / run['fold'] / f'{phase}_ids.parquet')
        keys = frozen_keys(path, entry)['pkg_no']
        if keys.isin(holdout['pkg_no']).any():
            raise ValueError(f'Holdout overlaps the locked checkpoint’s {phase} cohort')
        verified_keys[phase] = keys
    fit = pd.concat([verified_keys['fit'], verified_keys['ngboost_censored_fit']], ignore_index=True)
    if pkg_ids_sha256(fit) != model.training_ids_sha256_:
        raise ValueError('Artifact fitting IDs do not match the frozen keys')
    del verified_keys, fit

    print(f'Evaluating locked checkpoint on {len(holdout):,} frozen holdout rows', flush=True)
    evaluation = pd.read_parquet(train, columns=[*SHARED_COLUMNS, 'y_total_hours'], use_threads=False,
                                 filters=[('pkg_no', 'in', holdout['pkg_no'].tolist())])
    if len(evaluation) != len(holdout) or _key_digest(evaluation) != split['holdout']['keys_sha256']:
        raise ValueError('Holdout rows do not match the frozen keys')
    times = split['folds']['holdout']['times']
    if not (evaluation['issue_time'].ge(pd.Timestamp(times['C']))
            & evaluation['issue_time'].lt(pd.Timestamp(times['eval_end']))).all():
        raise ValueError('Holdout rows fall outside the recorded issue window')
    batches = []
    for start in range(0, len(evaluation), PREDICTION_BATCH_ROWS):
        batch = evaluation.iloc[start:start + PREDICTION_BATCH_ROWS].loc[:, list(SHARED_COLUMNS)]
        batches.append(pd.DataFrame({'pkg_no': batch['pkg_no'], 'pred_hours': model.predict(encoder.transform(batch))}))
    predictions = pd.concat(batches, ignore_index=True)
    truth = evaluation[['pkg_no', 'lgs_company_nm', 'y_total_hours']]
    metrics, carriers = score_predictions(truth, predictions)
    official, scorer_sha = _official_score(truth, predictions)
    if scorer_sha != run['official_scorer_sha256'] or any(
            not math.isclose(metrics[name], official[name], rel_tol=0., abs_tol=1e-8) for name in metrics):
        raise ValueError('Holdout scores differ from the unmodified official scorer')
    result = {
        'checked_at': timestamp(), 'model_run_id': run['run_id'], 'split_id': split_id,
        'rows': len(evaluation), 'issue_window': [times['C'], times['eval_end']],
        'holdout_keys_sha256': split['holdout']['keys_sha256'], 'holdout_isolated': True,
        'refit': False, 'official_scorer_sha256': scorer_sha, 'official_score_agrees': True, **official,
        **prediction_diagnostics(truth, predictions),
    }
    carriers.to_csv(audit_dir / 'by_carrier.csv', index=False)
    atomic_write_json(audit_dir / 'holdout_metrics.json', result)
    print(json.dumps(result), flush=True)
    return result


def export_test(run_id, model, encoder, test_source, output):
    original = checked_file(test_source, OFFICIAL_TEST_SHA256)
    expected_rows = EXPECTED_ROWS['test']
    unknown = Counter()
    missing = Counter()
    with TemporaryDirectory(dir=output.parent, prefix='.f4-predictions-') as staging:
        pending = Path(staging) / output.name
        rows = 0
        source = pd.read_csv(original, dtype='string', usecols=list(SHARED_COLUMNS), keep_default_na=False,
                             na_values=[''], encoding='utf-8-sig', chunksize=PREDICTION_BATCH_ROWS)
        with source, pending.open('w', encoding='utf-8', newline='') as handle:
            for raw in source:
                frame, _ = _normalize(raw.loc[:, list(SHARED_COLUMNS)], train=False)
                matrix = encoder.transform(frame)
                for column, counts in encoder.last_transform_summary_.items():
                    unknown[column] += counts['unknown']
                    missing[column] += counts['missing']
                predictions = pd.DataFrame({'pkg_no': frame['pkg_no'], 'pred_hours': model.predict(matrix)})
                predictions.to_csv(handle, index=False, header=rows == 0)
                rows += len(frame)
                print(f'Predicted {rows:,}/{expected_rows:,} test packages', flush=True)
        items = pd.read_csv(original, usecols=['pkg_no'], dtype='string', keep_default_na=False,
                            encoding='utf-8-sig')
        checked_file(original, OFFICIAL_TEST_SHA256)
        persisted = read_prediction_csv(pending)
        aligned = validate_predictions(items, persisted)
        if not persisted['pkg_no'].equals(items['pkg_no']) or len(aligned) != expected_rows:
            raise ValueError('CSV must cover the entire official test set in original row order')
        prediction_sha256 = sha256_file(pending)
        matches_submitted_csv = prediction_sha256 == SUBMITTED_CSV_SHA256
        if run_id == SELECTED_RUN and not matches_submitted_csv:
            raise ValueError('Output from the original checkpoint differs from the recorded submission CSV')
        hours = aligned['pred_hours']
        info = {
            'checked_at': timestamp(), 'valid': True, 'rows': len(aligned), 'columns': list(persisted.columns),
            'original_order_preserved': True, 'finite_positive_predictions': True,
            'prediction_file': output.name, 'prediction_sha256': prediction_sha256,
            'prediction_bytes': pending.stat().st_size, 'items_sha256': OFFICIAL_TEST_SHA256,
            'matches_submitted_csv': matches_submitted_csv, 'test_labels_available': False,
            'min_pred_hours': hours.min(), 'max_pred_hours': hours.max(), 'mean_pred_hours': hours.mean(),
            'quantiles': hours.quantile([.01, .5, .9, .99]).to_dict(), 'model_run_id': run_id,
            'unknown_categories': dict(unknown), 'missing_categories': dict(missing),
        }
        output.hardlink_to(pending)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True, help='Run ID of the original or locally retrained checkpoint')
    parser.add_argument('--output', required=True, type=project_path, help='New prediction CSV path')
    parser.add_argument('--audit-dir', required=True, type=project_path, help='New directory for validation and model provenance')
    parser.add_argument('--test-source', required=True, type=project_path, help='Unmodified official test CSV')
    parser.add_argument('--verify-holdout', action='store_true',
                        help='Also verify holdout using the local recorded training cache and split files')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Prediction output already exists')
    if args.output.suffix.lower() != '.csv':
        parser.error('Prediction output must end in .csv')
    inference_packages = {name: version(name) for name in INFERENCE_PACKAGES}
    if inference_packages != INFERENCE_PACKAGES:
        parser.error(f'Inference package versions must match {INFERENCE_PACKAGES}; found {inference_packages}')
    run, model, encoder, artifacts, run_sha = load_checkpoint(args.run_id)
    if args.verify_holdout and run is None:
        parser.error('--verify-holdout requires the original local training manifest and its inputs')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.audit_dir.mkdir(parents=True, exist_ok=False)
    selection = {
        'locked_at': timestamp(), 'model_run_id': args.run_id, 'model_run_manifest_sha256': run_sha,
        'model_sha256': artifacts['model'], 'encoder_sha256': artifacts['encoder'],
        'checkpoint_is_original': args.run_id == SELECTED_RUN,
    }
    atomic_write_json(args.audit_dir / 'selection.json', selection)
    holdout = None
    if args.verify_holdout:
        holdout = assess_holdout(run, model, encoder, ROOT / 'data/processed/core', args.audit_dir)
    test = export_test(args.run_id, model, encoder, args.test_source, args.output)
    atomic_write_json(args.audit_dir / 'validation.json', test)
    modules = ('data.py', 'features.py', 'metrics.py', 'models.py', 'ngboost_model.py')
    atomic_write_json(args.audit_dir / 'manifest.json', {
        **selection, 'status': 'complete', 'completed_at': timestamp(),
        'configuration': model.params,
        'prediction_rule': 'max(Q90, Q97 - 24)', 'holdout': holdout, 'test': test,
        'export_script_sha256': sha256_file(__file__), 'inference_packages': inference_packages,
        'inference_source_sha256': {name: sha256_file(ROOT / 'src/f4' / name) for name in modules},
        'environment': execution_environment(),
    })
    print(f'Validated {test["rows"]:,} test predictions, SHA-256 {test["prediction_sha256"]}', flush=True)


if __name__ == '__main__':
    main()
