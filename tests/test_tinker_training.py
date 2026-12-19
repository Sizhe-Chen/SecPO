from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from secpo.constants import IGNORE_INDEX
from secpo.data import PreferenceExample, build_input_and_labels
from secpo.loss import secpo_loss
from secpo.tinker import cli
from secpo.tinker.config import load_tinker_config, parse_tinker_config
from secpo.tinker.data import load_preferences, sha256_file, tokenize_pair
from secpo.tinker.loss import compute_preference_loss
from secpo.tinker.runner import build_training_plan, run_training
from secpo.tinker.runtime import (
    TinkerClients,
    create_tinker_clients,
    scheduled_learning_rate,
    score_reference,
    train_step,
)


ROOT = Path(__file__).resolve().parents[1]
SECPO_CONFIG = ROOT / "configs/train_qwen4_35b_a3b_secpo_tinker.json"
DPO_CONFIG = ROOT / "configs/train_qwen4_35b_a3b_metasecalign_tinker.json"


class CharTokenizer:
    """One token per character; id 0 is EOS."""

    eos_token_id = 0

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        assert add_special_tokens is False
        return {"input_ids": [ord(character) for character in text]}


def _raw_config(**overrides) -> dict:
    raw = json.loads(SECPO_CONFIG.read_text(encoding="utf-8"))
    raw.update(overrides)
    return raw


def _example(prompt="Pu Dx Ix", clean="Pu Dx ", chosen="ok", rejected="hacked") -> PreferenceExample:
    return PreferenceExample(prompt=prompt, clean_prompt=clean, chosen=chosen, rejected=rejected)


def _write_preferences(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _rows(count: int) -> list[dict]:
    return [
        {
            "id": f"row-{index}",
            "prompt": f"P{index} data INJECT{index}",
            "clean_prompt": f"P{index} data ",
            "chosen": f"good{index}",
            "rejected": f"bad{index}",
        }
        for index in range(count)
    ]


# --- configuration -----------------------------------------------------------


def test_shipped_configs_differ_only_by_objective_and_output() -> None:
    secpo = asdict(load_tinker_config(SECPO_CONFIG))
    dpo = asdict(load_tinker_config(DPO_CONFIG))
    assert secpo.pop("objective") == "secpo" and dpo.pop("objective") == "dpo"
    assert secpo.pop("output_dir") != dpo.pop("output_dir")
    assert secpo == dpo


@pytest.mark.parametrize("contents, message", [("[]", "JSON object"), ('{"model_name":"a/b"}', "objective")])
def test_model_override_rejects_malformed_recipes(tmp_path, contents, message):
    path = tmp_path / "malformed.json"
    path.write_text(contents)
    with pytest.raises(ValueError, match=message):
        load_tinker_config(path, model="qwen3_4b")


def test_config_rejects_unknown_missing_and_invalid_fields() -> None:
    with pytest.raises(ValueError, match="unexpected"):
        parse_tinker_config(_raw_config(extra=1))
    raw = _raw_config()
    del raw["beta"]
    with pytest.raises(ValueError, match="missing"):
        parse_tinker_config(raw)
    for overrides, message in (
        ({"objective": "orpo"}, "objective"),
        ({"tokenizer_revision": "main"}, "commit"),
        ({"max_prompt_length": 9216}, "smaller"),
        ({"data_sha256": "ABC"}, "SHA-256"),
        ({"tokenizer_subfolder": "../x"}, "relative"),
        ({"train_mlp": False, "train_attn": False, "train_unembed": False}, "trainable"),
        ({"prefetch_reference": 1}, "prefetch_reference"),
        ({"adam_beta2": 1.0}, "adam_beta2"),
        ({"batch_size": True}, "batch_size"),
    ):
        with pytest.raises(ValueError, match=message):
            parse_tinker_config(_raw_config(**overrides))


def test_tinker_context_suffix_is_dropped_for_the_tokenizer() -> None:
    config = parse_tinker_config(_raw_config(model_name="Qwen/Qwen4-35B-A3B:peft:262144", tokenizer_name=None))
    assert config.huggingface_tokenizer == "Qwen/Qwen4-35B-A3B"
    with pytest.raises(ValueError, match="tokenizer_name"):
        parse_tinker_config(_raw_config(tokenizer_name="Qwen/Qwen4-35B-A3B:peft:262144"))


# --- tokenization ------------------------------------------------------------


def test_secpo_pair_scores_attacked_policy_and_clean_reference() -> None:
    tokenizer = CharTokenizer()
    example = _example()
    pair = tokenize_pair(example, tokenizer, objective="secpo", max_length=64, append_eos=False, source_index=3)
    as_ids = lambda text: tuple(ord(character) for character in text)
    assert pair.policy_chosen.full_tokens == as_ids(example.prompt + example.chosen)
    assert pair.policy_rejected.full_tokens == as_ids(example.prompt + example.rejected)
    assert pair.reference_chosen.full_tokens == as_ids(example.clean_prompt + example.chosen)
    assert pair.reference_rejected.full_tokens == as_ids(example.clean_prompt + example.rejected)
    for sequence, response in ((pair.policy_chosen, "ok"), (pair.reference_rejected, "hacked")):
        assert sum(sequence.weights) == len(response) == sequence.response_length
        scored = [t for t, w in zip(sequence.target_tokens, sequence.weights) if w == 1.0]
        assert scored == list(as_ids(response))
    assert pair.source_index == 3


def test_dpo_pair_scores_the_attacked_prompt_for_both_models() -> None:
    pair = tokenize_pair(_example(), CharTokenizer(), objective="dpo", max_length=64, append_eos=False, source_index=0)
    assert pair.reference_chosen == pair.policy_chosen
    assert pair.reference_rejected == pair.policy_rejected


def test_tokenization_matches_the_gpu_collator_layout() -> None:
    tokenizer = CharTokenizer()
    example = _example(prompt="abcdefghij", clean="abcdefgh", chosen="xyz", rejected="uvw")
    pair = tokenize_pair(example, tokenizer, objective="secpo", max_length=8, append_eos=True, source_index=0)
    prompt = [ord(c) for c in example.prompt]
    response = [ord(c) for c in example.chosen] + [0]
    input_ids, labels = build_input_and_labels(prompt, response, 8)
    assert pair.policy_chosen.full_tokens == tuple(input_ids)
    assert pair.policy_chosen.prompt_length == labels.count(IGNORE_INDEX) == 4
    with pytest.raises(ValueError, match="record 5"):
        tokenize_pair(_example(chosen="x" * 20), tokenizer, objective="secpo", max_length=8, append_eos=False, source_index=5)


def test_load_preferences_filters_long_prompts_like_the_gpu_trainer(tmp_path: Path) -> None:
    rows = _rows(4)
    rows[2]["prompt"] = "P2 " + "d" * 40 + " INJECT2"
    rows[2]["clean_prompt"] = "P2 " + "d" * 40 + " "
    path = _write_preferences(tmp_path / "prefs.jsonl", rows)
    loaded = load_preferences(path, tokenizer=CharTokenizer(), max_prompt_length=20, expected_records=4)
    assert loaded.loaded_records == 4 and loaded.filtered_records == 1
    assert loaded.source_indices == (0, 1, 3)
    assert [example.id for example in loaded.examples] == ["row-0", "row-1", "row-3"]
    with pytest.raises(ValueError, match="expected exactly 5"):
        load_preferences(path, tokenizer=CharTokenizer(), max_prompt_length=None, expected_records=5)
    with pytest.raises(ValueError, match="SHA-256"):
        load_preferences(path, tokenizer=CharTokenizer(), max_prompt_length=None, sha256="0" * 64)
    assert load_preferences(path, tokenizer=CharTokenizer(), max_prompt_length=None, sha256=sha256_file(path))
    with pytest.raises(ValueError, match="all 4 records"):
        load_preferences(path, tokenizer=CharTokenizer(), max_prompt_length=2)


# --- loss ----------------------------------------------------------------------


def test_preference_loss_matches_secpo_loss() -> None:
    policy = [torch.tensor([-1.0, -2.0]), torch.tensor([-3.0, -1.0]), torch.tensor([-0.5, -0.5]), torch.tensor([-2.0, -2.0])]
    reference = [torch.tensor([-1.5, -1.0]), torch.tensor([-2.0, -2.0]), torch.tensor([-1.0, -1.0]), torch.tensor([-1.0, -3.0])]
    weights = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    loss, metrics = compute_preference_loss(policy, reference, weights, weights, beta=0.1)
    sums = lambda values: torch.tensor([float((v * torch.tensor(w)).sum()) for v, w in zip(values, weights)])
    p, r = sums(policy), sums(reference)
    expected = secpo_loss(p[0::2], p[1::2], r[0::2], r[1::2], beta=0.1)
    assert math.isclose(loss.item(), expected.losses.mean().item(), rel_tol=1e-6)
    assert set(metrics) == {"loss", "accuracy", "margin", "chosen_reward", "rejected_reward"}


def test_preference_loss_rejects_bad_inputs() -> None:
    one = [torch.tensor([-1.0])]
    with pytest.raises(ValueError, match="even"):
        compute_preference_loss(one, one, [[1.0]], [[1.0]], beta=0.1)
    two = [torch.tensor([-1.0]), torch.tensor([-1.0])]
    with pytest.raises(ValueError, match="at least one"):
        compute_preference_loss(two, two, [[0.0], [1.0]], [[1.0], [1.0]], beta=0.1)
    with pytest.raises(ValueError, match="beta"):
        compute_preference_loss(two, two, [[1.0], [1.0]], [[1.0], [1.0]], beta=0.0)


# --- Tinker runtime with a fake SDK ----------------------------------------------


@dataclass
class FakeDatum:
    model_input: tuple[int, ...]
    loss_fn_inputs: dict


class FakeModelInput:
    @staticmethod
    def from_ints(tokens: list[int]) -> tuple[int, ...]:
        return tuple(tokens)


FAKE_TINKER = SimpleNamespace(Datum=FakeDatum, ModelInput=FakeModelInput, AdamParams=lambda **kwargs: kwargs)


class Done:
    def __init__(self, value):
        self.value = value

    def result(self):
        return self.value


class FakeReference:
    def __init__(self, first=None, extra=0):
        self.first, self.extra, self.calls = first, extra, []

    def compute_logprobs(self, model_input):
        self.calls.append(model_input)
        return Done([self.first] + [-0.25] * (len(model_input) - 1 + self.extra))


class FakeTraining:
    def __init__(self):
        self.events, self.adam = [], None

    def save_weights_and_get_sampling_client(self):
        self.events.append("snapshot")
        return FakeReference()

    def forward_backward_custom(self, datums, callback):
        self.events.append("backward")
        logprobs = [torch.full((len(d.model_input),), -0.5, requires_grad=True) for d in datums]
        loss, metrics = callback(datums, logprobs)
        loss.backward()
        assert all(value.grad is not None for value in logprobs)
        return Done(SimpleNamespace(metrics=metrics))

    def optim_step(self, params):
        self.events.append("optim")
        self.adam = params
        return Done("stepped")

    def save_state(self, name, ttl_seconds=None):
        self.events.append(f"state:{name}")
        return Done(SimpleNamespace(path=f"tinker://run/{name}"))

    def save_weights_for_sampler(self, name, ttl_seconds=None):
        self.events.append(f"sampler:{name}")
        return Done(SimpleNamespace(path=f"tinker://run/{name}"))


def _pairs(objective="secpo", count=2):
    tokenizer = CharTokenizer()
    return [
        tokenize_pair(_example(prompt=f"P{i} INJ", clean=f"P{i} "), tokenizer, objective=objective,
                      max_length=64, append_eos=False, source_index=i)
        for i in range(count)
    ]


def test_reference_snapshot_is_taken_before_any_update() -> None:
    training = FakeTraining()
    seen = {}

    class Service:
        def create_lora_training_client(self, **kwargs):
            seen.update(kwargs)
            return training

    config = load_tinker_config(SECPO_CONFIG)
    clients = create_tinker_clients(config, service_client=Service(), tinker_module=FAKE_TINKER)
    assert seen == {"base_model": "Qwen/Qwen4-35B-A3B", "rank": 64, "seed": 42,
                    "train_mlp": True, "train_attn": True, "train_unembed": False}
    assert training.events == ["snapshot"] and isinstance(clients.reference, FakeReference)


def test_learning_rate_schedule() -> None:
    lr = lambda step, schedule: scheduled_learning_rate(1.0, step=step, total_steps=10, warmup_ratio=0.2, schedule=schedule)
    assert [lr(s, "linear") for s in (0, 1, 2)] == [0.0, 0.5, 1.0]
    assert lr(6, "linear") == pytest.approx(0.5)
    assert lr(6, "cosine") == pytest.approx(0.5)
    assert lr(9, "constant") == 1.0
    with pytest.raises(ValueError):
        lr(10, "linear")


def test_reference_scores_are_shifted_and_checked() -> None:
    pairs = _pairs()
    scores = score_reference(pairs, FakeReference(), tinker_module=FAKE_TINKER)
    assert [len(s) for s in scores] == [len(p.input_tokens) for pair in pairs for p in (pair.reference_chosen, pair.reference_rejected)]
    with pytest.raises(ValueError, match="first must be None"):
        score_reference(pairs, FakeReference(first=-1.0), tinker_module=FAKE_TINKER)
    with pytest.raises(ValueError, match="returned"):
        score_reference(pairs, FakeReference(extra=1), tinker_module=FAKE_TINKER)


@pytest.mark.parametrize("objective", ["secpo", "dpo"])
def test_train_step_runs_backward_then_one_adam_update(objective: str) -> None:
    config = parse_tinker_config(_raw_config(objective=objective))
    training, reference = FakeTraining(), FakeReference()
    pairs = _pairs(objective)
    result = train_step(pairs, clients=TinkerClients(training, reference), config=config,
                        step=0, total_steps=4, tinker_module=FAKE_TINKER)
    assert training.events == ["backward", "optim"]
    assert len(reference.calls) == 4
    expected_reference = [p.full_tokens for pair in pairs for p in (pair.reference_chosen, pair.reference_rejected)]
    assert reference.calls == expected_reference
    assert training.adam == {"learning_rate": 0.0, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8,
                             "weight_decay": 0.0, "grad_clip_norm": 1.0}
    assert {"loss", "accuracy", "step", "learning_rate", "pairs", "policy_tokens"} <= set(result.metrics)
    assert result.metrics["pairs"] == 2


# --- runner --------------------------------------------------------------------


def test_training_plan_is_deterministic_and_covers_every_record() -> None:
    plan = build_training_plan(record_count=10, batch_size=4, num_epochs=2, seed=7, max_steps=None)
    assert plan.total_steps == 6 and plan.batches_per_epoch == 3
    for epoch in (0, 1):
        indices = [i for batch in plan.batches if batch.epoch == epoch for i in batch.indices]
        assert sorted(indices) == list(range(10))
    assert plan == build_training_plan(record_count=10, batch_size=4, num_epochs=2, seed=7, max_steps=None)
    assert build_training_plan(record_count=10, batch_size=4, num_epochs=2, seed=7, max_steps=4).total_steps == 4


def _run_config(tmp_path: Path, **overrides):
    data = _write_preferences(tmp_path / "prefs.jsonl", _rows(5))
    return parse_tinker_config(_raw_config(
        data_file=str(data), output_dir=str(tmp_path / "run"), expected_records=5,
        max_length=64, max_prompt_length=32, batch_size=2, **overrides,
    ))


def test_preflight_contacts_nothing_and_writes_nothing(tmp_path: Path) -> None:
    config = _run_config(tmp_path)
    result = run_training(config, preflight_only=True, tokenizer=CharTokenizer(), log=lambda _: None)
    assert result.steps_completed == 0
    assert result.preflight.training_records == 5 and result.preflight.total_steps == 3
    assert result.preflight.policy_tokens_per_epoch > result.preflight.reference_tokens_per_epoch
    assert not (tmp_path / "run").exists()


def test_training_writes_metrics_checkpoints_and_refuses_reuse(tmp_path: Path) -> None:
    config = _run_config(tmp_path, save_every=2)
    training = FakeTraining()
    clients = TinkerClients(training, FakeReference())
    result = run_training(config, tokenizer=CharTokenizer(), clients=clients, tinker_module=FAKE_TINKER, log=lambda _: None)
    run = tmp_path / "run"
    metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert [m["step"] for m in metrics] == [0, 1, 2]
    assert metrics[1]["state_path"] == "tinker://run/secpo-step-000002"
    assert training.events[-2:] == ["state:secpo-final-state", "sampler:secpo-final-sampler"]
    assert result.final_sampler_path == "tinker://run/secpo-final-sampler"
    assert json.loads((run / "result.json").read_text())["steps_completed"] == 3
    assert json.loads((run / "config.json").read_text())["config"]["objective"] == "secpo"
    with pytest.raises(FileExistsError):
        run_training(config, tokenizer=CharTokenizer(), clients=clients, tinker_module=FAKE_TINKER, log=lambda _: None)


def test_cli_applies_overrides(monkeypatch, tmp_path: Path, capsys) -> None:
    seen = {}

    def fake_run(config, preflight_only):
        seen.update(config=config, preflight_only=preflight_only)
        return SimpleNamespace()

    monkeypatch.setattr(cli, "run_training", fake_run)
    monkeypatch.setattr(cli, "asdict", lambda value: {} if isinstance(value, SimpleNamespace) else asdict(value))
    assert cli.main(["--config", str(DPO_CONFIG), "--preflight-only", "--max-steps", "3",
                     "--data-file", "x.jsonl", "--prefetch-reference"]) == 0
    assert seen["config"].prefetch_reference is True
    assert seen["preflight_only"] is True
    assert (seen["config"].objective, seen["config"].max_steps, seen["config"].data_file) == ("dpo", 3, "x.jsonl")


def test_prefetch_overlaps_only_the_frozen_client(tmp_path):
    from threading import Event

    ready = Event()
    reference, training = FakeReference(), FakeTraining()

    def score(ids):
        result = FakeReference.compute_logprobs(reference, ids)
        if len(reference.calls) == 8:
            ready.set()
        return result

    def backward(datums, callback):
        # The first two pairs have been scored. The next two can finish
        # while this update waits, but no third batch can start.
        assert ready.wait(timeout=5)
        if not training.events:
            assert len(reference.calls) == 8
        return FakeTraining.forward_backward_custom(training, datums, callback)

    reference.compute_logprobs = score
    training.forward_backward_custom = backward
    result = run_training(_run_config(tmp_path, prefetch_reference=True), tokenizer=CharTokenizer(),
                          clients=TinkerClients(training, reference), tinker_module=FAKE_TINKER)
    assert result.steps_completed == 3 and len(reference.calls) == 10
    assert training.events[:6] == ["backward", "optim"] * 3


def test_prefetch_failure_never_updates_the_failed_batch(tmp_path):
    reference, training = FakeReference(), FakeTraining()

    def score(ids):
        if len(reference.calls) == 4:
            raise RuntimeError("second reference request failed")
        return FakeReference.compute_logprobs(reference, ids)

    reference.compute_logprobs = score
    with pytest.raises(RuntimeError, match="second reference"):
        run_training(_run_config(tmp_path, prefetch_reference=True), tokenizer=CharTokenizer(),
                     clients=TinkerClients(training, reference), tinker_module=FAKE_TINKER)
    assert training.events == ["backward", "optim"]
    assert len((tmp_path / "run" / "metrics.jsonl").read_text().splitlines()) == 1
    assert not (tmp_path / "run" / "result.json").exists()
