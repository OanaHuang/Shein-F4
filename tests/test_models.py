"""Synthetic checks for features and shared model helpers."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from f4.features import FeatureBuilder, SHARED_COLUMNS
from f4.models import load_model, positive_prediction, save_model


def synthetic_raw(n=8, prefix=''):
    """Issue-time fields only; keys deliberately contain leading zeroes."""
    frame = pd.DataFrame({column: [column + '_A'] * n for column in SHARED_COLUMNS})
    frame['pkg_no'] = [f'{prefix}{index:06d}' for index in range(n)]
    frame['weight'] = np.arange(n, dtype='float32') * 10 + 200
    frame['pkg_goods_cnt'] = np.arange(n) % 4 + 1
    frame['pay_time'] = pd.date_range('2026-08-01', periods=n, freq='h')
    frame['issue_time'] = frame['pay_time'] + pd.Timedelta(hours=3)
    frame.index = np.arange(n) * 2 + 100
    return frame


class FeatureSmoke(unittest.TestCase):
    def test_unknown_categories_and_dictionary_roundtrip(self):
        raw = synthetic_raw()
        builder = FeatureBuilder().fit(raw)
        changed = synthetic_raw(3, prefix='eval_')
        changed.loc[changed.index[0], 'shpp_chnl'] = 'NEW_CHANNEL'
        changed.loc[changed.index[1], 'shpp_chnl'] = None
        result = builder.transform(changed)
        self.assertEqual(list(result.index), list(changed.index))
        self.assertEqual(len(result), 3)
        self.assertEqual(result.iloc[0]['unknown__shpp_chnl'], 1)
        self.assertEqual(result.iloc[0]['cat__shpp_chnl'], 1)
        self.assertEqual(result.iloc[1]['missing__shpp_chnl'], 1)
        self.assertEqual(result.iloc[1]['cat__shpp_chnl'], 0)
        self.assertNotIn('NEW_CHANNEL', builder.category_maps_['shpp_chnl'])
        self.assertNotIn('pkg_no', result)
        self.assertFalse(any('post_no' in column for column in result))
        self.assertEqual(raw.iloc[0]['pkg_no'], '000000')
        restored = FeatureBuilder.from_dict(json.loads(json.dumps(builder.to_dict())))
        pd.testing.assert_frame_equal(result, restored.transform(changed))
        tampered = json.loads(json.dumps(builder.to_dict()))
        tampered['category_maps']['shpp_chnl']['shpp_chnl_A'] = 99
        with self.assertRaisesRegex(ValueError, 'digest'):
            FeatureBuilder.from_dict(tampered)

    def test_extra_targets_nodes_and_bad_keys_are_rejected(self):
        for column in ('y_total_hours', 'sign_time', 'pack_time', 'future_unknown'):
            raw = synthetic_raw()
            raw[column] = 1
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, 'Forbidden'):
                FeatureBuilder().fit(raw)
        raw = synthetic_raw()
        raw.loc[raw.index[1], 'pkg_no'] = raw.iloc[0]['pkg_no']
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            FeatureBuilder().fit(raw)
        raw = synthetic_raw().drop(columns='issue_time')
        with self.assertRaisesRegex(ValueError, 'Missing shared'):
            FeatureBuilder().fit(raw)

    def test_invalid_weights_counts_and_negative_elapsed_are_flagged(self):
        raw = synthetic_raw()
        raw.loc[raw.index[0], 'pkg_goods_cnt'] = 0
        raw.loc[raw.index[1], 'weight'] = np.inf
        raw.loc[raw.index[2], 'issue_time'] = raw.iloc[2]['pay_time'] - pd.Timedelta(hours=1)
        result = FeatureBuilder().fit_transform(raw)
        self.assertTrue(np.isnan(result.iloc[0]['weight_per_item']))
        self.assertEqual(result.iloc[0]['goods_count_invalid'], 1)
        self.assertTrue(np.isnan(result.iloc[1]['weight']))
        self.assertEqual(result.iloc[1]['weight_invalid'], 1)
        self.assertEqual(result.iloc[2]['elapsed_negative'], 1)
        self.assertTrue(np.isnan(result.iloc[2]['elapsed_hours']))
        self.assertFalse(np.isinf(result.to_numpy()).any())


class ModelHelperSmoke(unittest.TestCase):
    def test_output_floor(self):
        np.testing.assert_array_equal(positive_prediction([20., 0., -1.], .5), [20., .5, .5])
        with self.assertRaisesRegex(ValueError, 'finite'):
            positive_prediction([np.inf])

    def test_artifact_roundtrip_and_overwrite_protection(self):
        encoder = FeatureBuilder().fit(synthetic_raw())
        evaluation = synthetic_raw(3, prefix='eval_')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'synthetic.pkl'
            save_model(encoder, path)
            pd.testing.assert_frame_equal(load_model(path).transform(evaluation), encoder.transform(evaluation))
            with self.assertRaises(FileExistsError):
                save_model(encoder, path)


if __name__ == '__main__':
    unittest.main()
