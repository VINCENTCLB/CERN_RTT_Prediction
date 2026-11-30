import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    'flow_preprocessor', Path(__file__).resolve().parents[1] / 'processing' / 'preprocessor.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def row(start_rtt, app, flow_start='2026-10-10T10:00:00+00:00', **extra):
    return {'flow_start': flow_start, 'start_rtt': start_rtt, 'meta.application': app,
            'meta.experiment_name': 'cms', 'meta.activity_id': 1, 'meta.ip_version': 6, **extra}


class FlowPreprocessorTests(unittest.TestCase):
    def test_training_fit_unknown_missing_and_saved_state(self):
        train = [row(2.0, 'xrdcp'), row(10.0, None), row(None, 'xrdcp')]
        val = [row(4.0, 'new-app'), row(None, None)]
        prep = module.FlowPreprocessor().fit(train)
        before = prep.transform(val)
        self.assertEqual(before['x_num'].shape, (2, 6))
        self.assertEqual(before['x_cat'].shape, (2, 4))
        self.assertEqual(before['x_num'].dtype, np.float32)
        self.assertEqual(before['x_cat'].dtype, np.int64)
        self.assertEqual(before['x_cat'][:, 0].tolist(), [module.UNKNOWN, module.MISSING])
        self.assertEqual(before['x_num'][:, -1].tolist(), [0.0, 1.0])
        self.assertTrue(np.isfinite(before['x_num']).all())
        self.assertNotIn('new-app', prep.vocabularies['meta.application'])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'metadata.json'
            prep.save(path)
            loaded = module.FlowPreprocessor.load(path)
            after = loaded.transform(val)
            np.testing.assert_array_equal(before['x_num'], after['x_num'])
            np.testing.assert_array_equal(before['x_cat'], after['x_cat'])
            self.assertEqual(prep.category_cardinalities, loaded.category_cardinalities)

    def test_future_fields_do_not_change_model_inputs(self):
        prep = module.FlowPreprocessor().fit([row(2, 'xrdcp'), row(3, 'http-put')])
        original = row(2, 'xrdcp')
        with_future = row(2, 'xrdcp', delta_rtt=200, end_rtt=202,
                          flow_end='2026-10-11T10:00:00+00:00', endpoints_reversed=True)
        left, right = prep.transform([original]), prep.transform([with_future])
        np.testing.assert_array_equal(left['x_num'], right['x_num'])
        np.testing.assert_array_equal(left['x_cat'], right['x_cat'])

    def test_utc_equivalent_timestamps_and_negative_rtt(self):
        train = [row(-2, 'a', '2026-10-10T10:00:00+00:00'), row(3, 'b')]
        prep = module.FlowPreprocessor().fit(train)
        values = prep.transform([row(-2, 'a', '2026-10-10T10:00:00Z'),
                                 row(-2, 'a', '2026-10-10T06:00:00-04:00')])
        np.testing.assert_array_equal(values['x_num'][0], values['x_num'][1])
        with self.assertRaisesRegex(ValueError, 'timezone-aware'):
            prep.transform([row(1, 'a', '2026-10-10T10:00:00')])

    def test_empty_and_unfitted(self):
        with self.assertRaisesRegex(ValueError, 'Fit or load'):
            module.FlowPreprocessor().transform([])
        prep = module.FlowPreprocessor().fit([row(None, 'a')])
        transformed = prep.transform([])
        self.assertEqual(transformed['x_num'].shape, (0, 6))
        self.assertEqual(transformed['x_cat'].shape, (0, 4))

    def test_pandas_na_when_available(self):
        try:
            import pandas as pd
        except ImportError:
            self.skipTest('pandas is optional')
        prep = module.FlowPreprocessor().fit([row(1, 'known')])
        values = prep.transform([row(pd.NA, pd.NA)])
        self.assertEqual(values['x_cat'][0, 0], module.MISSING)
        self.assertEqual(values['x_num'][0, -1], 1)


if __name__ == '__main__':
    unittest.main()
