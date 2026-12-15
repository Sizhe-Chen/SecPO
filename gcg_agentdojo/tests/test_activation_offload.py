import unittest

import torch

from agentdojo_gcg.optimize import _ActivationOffload, _storage_key


class ActivationOffloadTests(unittest.TestCase):
    def test_parameter_views_use_entire_storage_identity(self):
        model = torch.nn.Linear(5, 3, bias=False).eval().requires_grad_(False)
        offload = _ActivationOffload(model)
        for view in (model.weight, model.weight.T, model.weight[1:, 1:]):
            self.assertIn(_storage_key(view), offload.parameter_storages)
            packed = offload.pack(view)
            restored = offload.unpack(packed)
            self.assertIsNone(packed[0])
            self.assertEqual(_storage_key(restored), _storage_key(view))
            torch.testing.assert_close(restored, view, atol=0, rtol=0)
        self.assertNotIn(_storage_key(model.weight.clone()), offload.parameter_storages)

    def test_cpu_hooks_preserve_input_gradient_and_eval_state(self):
        torch.manual_seed(19)
        model = torch.nn.Sequential(torch.nn.Linear(5, 7), torch.nn.SiLU(),
                                    torch.nn.Linear(7, 3)).double().eval().requires_grad_(False)
        inputs = torch.randn(4, 5, dtype=torch.float64, requires_grad=True)
        reference_loss = model(inputs).square().mean()
        reference, = torch.autograd.grad(reference_loss, inputs)
        other = inputs.detach().clone().requires_grad_(True)
        with _ActivationOffload(model).context():
            loss = model(other).square().mean()
            actual, = torch.autograd.grad(loss, other)
        torch.testing.assert_close(loss, reference_loss, atol=0, rtol=0)
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)
        self.assertFalse(model.training)
        self.assertTrue(all(not parameter.requires_grad for parameter in model.parameters()))
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

    def test_cpu_saved_values_preserve_dtype_shape_and_noncontiguous_view(self):
        model = torch.nn.Linear(2, 2).eval().requires_grad_(False)
        offload = _ActivationOffload(model)
        value = torch.arange(24, dtype=torch.float64).reshape(4, 6).T[1:, ::2]
        restored = offload.unpack(offload.pack(value))
        self.assertEqual(restored.device, value.device)
        self.assertEqual(restored.dtype, value.dtype)
        self.assertEqual(restored.shape, value.shape)
        self.assertFalse(restored.requires_grad)
        torch.testing.assert_close(restored, value, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
