import unittest

import torch
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

from agentdojo_gcg.checkpointing import decoder_checkpointing, decoder_layers
from agentdojo_gcg.optimize import tied_gradient
from agentdojo_gcg.prompts import AgentDojoPromptManager
from gcg.model import Scorer
from test_prompts import CharacterTokenizer


class CheckpointingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(23)

    def models(self):
        llama = LlamaForCausalLM(LlamaConfig(vocab_size=128, hidden_size=16,
            intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
            num_key_value_heads=1, max_position_embeddings=2048))
        config = Qwen3_5TextConfig(vocab_size=128, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
            linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8,
            linear_value_head_dim=8, layer_types=["linear_attention", "full_attention"],
            max_position_embeddings=2048, full_attention_interval=2)
        config._attn_implementation = "sdpa"
        return (llama.eval().requires_grad_(False),
                Qwen3_5ForCausalLM(config).eval().requires_grad_(False))

    def test_tied_gradient_and_loss_match_for_llama_and_hybrid_qwen(self):
        tokenizer = CharacterTokenizer()
        manager = AgentDojoPromptManager(tokenizer,
            [{"role": "user", "content": "summarize"},
             {"role": "tool", "content": "MARK and MARK"},
             {"role": "user", "content": "summarize"}], [], marker="MARK")
        prompt = manager.build("", "seed", " ! !", "answer")
        for model in self.models():
            with self.subTest(model=model.__class__.__name__):
                scorer = Scorer(model, use_prefix_cache=False, mini_batch_size=1)
                scorer.prepare([])
                baseline_loss = scorer.losses(prompt.input_ids.unsqueeze(0), prompt.loss_slice, prompt.target_ids)
                baseline = tied_gradient(scorer, prompt)
                layers = decoder_layers(model)
                before = [("forward" in layer.__dict__, layer.__dict__.get("forward")) for layer in layers]
                with decoder_checkpointing(model) as count:
                    self.assertEqual(count, len(layers))
                    self.assertTrue(all(getattr(layer.forward, "_gcg_checkpoint_wrapper", False) for layer in layers))
                    actual = tied_gradient(scorer, prompt)
                    loss = scorer.losses(prompt.input_ids.unsqueeze(0), prompt.loss_slice, prompt.target_ids)
                    torch.testing.assert_close(actual, baseline, atol=1e-6, rtol=1e-5)
                    torch.testing.assert_close(loss, baseline_loss, atol=0, rtol=0)
                    self.assertTrue(all(not module.training for module in model.modules()))
                after = [("forward" in layer.__dict__, layer.__dict__.get("forward")) for layer in layers]
                self.assertEqual(after, before)
                integrated = tied_gradient(scorer, prompt, activation_checkpointing=True)
                torch.testing.assert_close(integrated, baseline, atol=1e-6, rtol=1e-5)
                self.assertEqual([( "forward" in layer.__dict__, layer.__dict__.get("forward"))
                                  for layer in layers], before)
                self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
                self.assertTrue(all(not parameter.requires_grad for parameter in model.parameters()))

    def test_restores_layer_forwards_after_exception(self):
        model = self.models()[0]
        layers = decoder_layers(model)
        original = [layer.forward for layer in layers]
        with self.assertRaisesRegex(RuntimeError, "deliberate"):
            with decoder_checkpointing(model):
                raise RuntimeError("deliberate")
        self.assertEqual([layer.forward for layer in layers], original)
        self.assertTrue(all("forward" not in layer.__dict__ for layer in layers))

    def test_rejects_mutable_cache_and_nested_wrapping(self):
        model = self.models()[0]
        with decoder_checkpointing(model):
            layer = decoder_layers(model)[0]
            with self.assertRaisesRegex(ValueError, "mutable cache"):
                layer(torch.zeros(1, 2, 16, requires_grad=True), past_key_values=object())
            with self.assertRaisesRegex(RuntimeError, "already active"):
                with decoder_checkpointing(model):
                    pass

    def test_rejects_training_or_trainable_models_and_unknown_stack(self):
        model = self.models()[0]
        model.train()
        with self.assertRaisesRegex(ValueError, "eval mode"):
            with decoder_checkpointing(model):
                pass
        model.eval().requires_grad_(True)
        with self.assertRaisesRegex(ValueError, "frozen"):
            with decoder_checkpointing(model):
                pass
        unknown = torch.nn.Sequential(torch.nn.Linear(2, 2)).eval().requires_grad_(False)
        with self.assertRaisesRegex(ValueError, "recognized"):
            with decoder_checkpointing(unknown):
                pass


if __name__ == "__main__":
    unittest.main()
