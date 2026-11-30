import importlib.util
import unittest
from pathlib import Path

import torch


path = Path(__file__).resolve().parents[1] / 'processing' / 'tiny_jepa.py'
spec = importlib.util.spec_from_file_location('tiny_jepa', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class TinyJEPATests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = module.TinyJEPA(num_continuous=3, cat_cardinalities=[4, 3], embed_dim=16, heads=2)
        self.x_num = torch.randn(8, 3)
        self.x_cat = torch.stack((torch.randint(0, 4, (8,)), torch.randint(0, 3, (8,))), dim=1)

    def test_shapes_masks_and_ema(self):
        self.model.train()
        result = self.model(self.x_num, self.x_cat)
        self.assertEqual(result['prediction'].shape, result['target'].shape)
        self.assertFalse(result['target'].requires_grad)
        for context, target in zip(result['context_indices'].tolist(), result['target_indices'].tolist()):
            self.assertEqual(sorted(context + target), list(range(5)))
            self.assertTrue(set(context).isdisjoint(target))
        self.assertTrue(torch.isfinite(result['loss']))
        old_target = next(self.model.target_tokenizer.parameters()).detach().clone()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        result['loss'].backward()
        self.assertTrue(all(p.grad is None for p in self.model.target_encoder.parameters()))
        self.assertTrue(all(p.grad is None for p in self.model.target_tokenizer.parameters()))
        optimizer.step()
        self.assertTrue(torch.equal(old_target, next(self.model.target_tokenizer.parameters())))
        new_context = next(self.model.context_tokenizer.parameters()).detach().clone()
        self.model.update_target(momentum=0.5)
        new_target = next(self.model.target_tokenizer.parameters()).detach()
        self.assertTrue(torch.allclose(new_target, old_target * 0.5 + new_context * 0.5))

    def test_masked_value_cannot_change_prediction(self):
        self.model.eval()
        target_indices = torch.ones(8, 1, dtype=torch.long)
        first = self.model(self.x_num, self.x_cat, target_indices=target_indices)
        changed = self.x_num.clone()
        changed[:, 1] += 100
        second = self.model(changed, self.x_cat, target_indices=target_indices)
        self.assertTrue(torch.allclose(first['prediction'], second['prediction']))
        self.assertFalse(torch.allclose(first['target'], second['target']))

    def test_identical_rows_have_no_across_sample_variation(self):
        result = self.model(self.x_num[:1].repeat(8, 1), self.x_cat[:1].repeat(8, 1))
        self.assertAlmostEqual(result['embedding_std'].item(), 0.0, places=6)


if __name__ == '__main__':
    unittest.main()
