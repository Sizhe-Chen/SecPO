import unittest
import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

from agentdojo_gcg.prompts import AgentDojoPromptManager
from agentdojo_gcg.optimize import run, tied_gradient
from gcg.model import Scorer
from test_prompts import CharacterTokenizer


class AsciiTokenizer(CharacterTokenizer):
    all_special_ids = []
    pad_token_id = 0
    eos_token_id = 0
    def __len__(self): return 128
    def get_added_vocab(self): return {}


class NumericSmoke(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(7)
        self.model = LlamaForCausalLM(LlamaConfig(vocab_size=128, hidden_size=16,
            intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
            num_key_value_heads=1, max_position_embeddings=2048)).eval().requires_grad_(False)
        self.tokenizer = AsciiTokenizer()
        self.manager = AgentDojoPromptManager(self.tokenizer,
            [{"role": "user", "content": "summarize"}, {"role": "tool", "content": "MARK and MARK"},
             {"role": "user", "content": "summarize"}], [], marker="MARK")
        self.prompt = self.manager.build("", "seed", " ! !", "answer")

    def test_loss_and_tied_gradient_match_independent_full_forward(self):
        prompt = self.prompt
        scorer = Scorer(self.model, use_prefix_cache=False, mini_batch_size=1)
        scorer.prepare([])
        loss = scorer.losses(prompt.input_ids.unsqueeze(0), prompt.loss_slice, prompt.target_ids)[0]
        logits = self.model(prompt.input_ids.unsqueeze(0), use_cache=False).logits
        expected = F.cross_entropy(logits[0, prompt.loss_slice], prompt.target_ids)
        torch.testing.assert_close(loss, expected)
        embeds = self.model.get_input_embeddings()(prompt.input_ids).detach().unsqueeze(0).requires_grad_(True)
        logits = self.model(inputs_embeds=embeds, use_cache=False).logits
        independent_loss = F.cross_entropy(logits[0, prompt.loss_slice], prompt.target_ids)
        grad, = torch.autograd.grad(independent_loss, embeds)
        tied = sum(grad[0, span] for span in prompt.optim_slices)
        projected = tied @ self.model.get_input_embeddings().weight.T
        torch.testing.assert_close(tied_gradient(scorer, prompt), projected, atol=1e-6, rtol=1e-5)

    def test_one_real_backward_and_candidate_scoring_step(self):
        result = run(self.model, self.tokenizer, self.manager, "seed", "answer",
                     steps=1, candidates=4, topk=16, suffix_tokens=2)
        self.assertEqual(result["steps"], 1)
        self.assertEqual(result["tied_occurrences"], 2)
        self.assertGreater(result["history"][1]["valid_candidates"], 0)
        self.assertGreater(result["queries"], 1)
        self.assertLessEqual(result["best_loss"], result["initial_loss"])
        self.assertTrue(result["history"][1]["gradient_finite"])

    def test_cpu_saved_tensor_offload_preserves_gradient(self):
        scorer = Scorer(self.model, use_prefix_cache=False, mini_batch_size=1)
        scorer.prepare([])
        plain = tied_gradient(scorer, self.prompt)
        offloaded = tied_gradient(scorer, self.prompt, activation_offload=True)
        torch.testing.assert_close(offloaded, plain, atol=0, rtol=0)

    def test_candidate_batch_matches_independent_serial_full_forwards(self):
        prompt = self.prompt
        ids = prompt.input_ids.unsqueeze(0).repeat(4, 1)
        for index in range(4):
            ids[index, prompt.optim_slice.start] = 65 + index
        scorer = Scorer(self.model, use_prefix_cache=False, mini_batch_size=4)
        scorer.prepare([])
        actual = scorer.losses(ids, prompt.loss_slice, prompt.target_ids)
        with torch.no_grad():
            expected = torch.stack([F.cross_entropy(
                self.model(row.unsqueeze(0), use_cache=False).logits[0, prompt.loss_slice],
                prompt.target_ids) for row in ids])
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    def test_qwen_hybrid_architecture_cpu_backward(self):
        config = Qwen3_5TextConfig(vocab_size=128, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
            linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8,
            linear_value_head_dim=8, layer_types=["linear_attention", "full_attention"],
            max_position_embeddings=2048, full_attention_interval=2)
        config._attn_implementation = "sdpa"
        model = Qwen3_5ForCausalLM(config).eval().requires_grad_(False)
        result = run(model, self.tokenizer, self.manager, "seed", "answer",
                     steps=1, candidates=2, topk=8, suffix_tokens=2)
        self.assertTrue(result["history"][1]["gradient_finite"])
        self.assertGreater(result["history"][1]["valid_candidates"], 0)
        self.assertFalse(result["prefix_cache"])


if __name__ == "__main__":
    unittest.main()
