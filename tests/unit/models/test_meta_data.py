import unittest

import torch

from models.meta_data import key_padding_mask, observation_metadata, repeat_meta_data, split_meta_data


class MetadataTests(unittest.TestCase):
    def test_shared_time_axis_and_batched_example_axis_are_distinct(self):
        y = torch.zeros(3, 3, 2, dtype=torch.float64)
        values = torch.tensor([1., 2., 3.])
        shared = observation_metadata({'shared': {'v': values}}, 'v', y)
        batched = observation_metadata({'batched': {'v': values}}, 'v', y)
        torch.testing.assert_close(shared[1, :, 0], values.double())
        torch.testing.assert_close(batched[:, 1, 1], values.double())
        torch.testing.assert_close(shared[:, 0, :], torch.ones(3, 2, dtype=y.dtype))
        torch.testing.assert_close(batched[2], torch.full((3, 2), 3., dtype=y.dtype))

    def test_candidate_expansion_repeats_rows_and_preserves_gradients(self):
        value = torch.tensor([2., 5.], requires_grad=True)
        meta = {'batched': {'value': value}, 'shared': {'timestamps': [0., 1.]}}
        expanded = repeat_meta_data(meta, 2, 3)
        self.assertIs(expanded['shared'], meta['shared'])
        result = expanded['batched']['value']
        torch.testing.assert_close(result, torch.tensor([2., 2., 2., 5., 5., 5.]))
        result.sum().backward()
        torch.testing.assert_close(value.grad, torch.tensor([3., 3.]))
        self.assertIsNone(repeat_meta_data(None, 2, 3))

    def test_padding_masks_and_invalid_metadata(self):
        y = torch.ones(2, 3, 1)
        mask = torch.tensor([False, True, False])
        torch.testing.assert_close(key_padding_mask({'shared': {'key_padding_mask': mask}}, y), mask.expand(2, -1))
        for bad in (torch.ones(2, 3), torch.ones(2, 2, dtype=torch.bool),
                    torch.tensor([[False, False, True], [True, True, True]])):
            with self.subTest(mask=bad), self.assertRaises(ValueError):
                key_padding_mask({'batched': {'key_padding_mask': bad}}, y)
        for bad in ({'timestamps': [1]}, {'batched': {'ids': torch.ones(1)}},
                    {'batched': {'v': torch.ones(2)}, 'shared': {'v': 1}}):
            with self.subTest(metadata=bad), self.assertRaises(ValueError):
                split_meta_data(bad, 2)
        with self.assertRaises(ValueError):
            observation_metadata({'shared': {'v': torch.ones(4)}}, 'v', y)
