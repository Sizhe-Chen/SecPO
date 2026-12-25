"""Every method on tiny random versions of the three models: what trains, what it computes, and what the exported checkpoint answers."""

from dataclasses import replace
import json
from pathlib import Path

from conftest import CONFIGS, EXPERTS, HIDDEN, INNER, LAYERS, MOE_LAYERS, TOP_K, pair, save_tiny, tiny_config, write_recipe
from accelerate import Accelerator
import pytest
from safetensors.torch import load_file
import torch
from transformers import AutoModelForCausalLM

from moesec import architectures, config, export, train
from moesec.calibrate import MAX_INERT_RATE, _visit, calibrate, calibration_batch
from moesec.experts import extra_experts, widen_biases, widen_rows
from moesec.policy import attach, count_trainable, load_policy
from secpo.data import BenignReferenceCollator
from secpo.trainer import SecPOTrainer

METHODS = {"lora": [], "lora_matched": [], "lora_experts": [], "defensive_token": [],
           "routed_one": ["--layer", "2"], "routed_all": [], "always_on_one": ["--layer", "2"], "always_on_all": []}


def base_model(folder, dtype=torch.float32):
    return AutoModelForCausalLM.from_pretrained(architectures.source(str(folder), None)[0], dtype=dtype).eval()


def tokenizer_of(folder):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(architectures.source(str(folder), None)[0])


def tokens(kind, folder, length=60):
    """Two attacked prompts with their answers, cut to one length."""
    text = [pair(kind, index)["prompt"] + pair(kind, index)["chosen"] * 9 for index in (3, 8)]
    return torch.tensor([row[:length] for row in tokenizer_of(folder)(text, add_special_tokens=False)["input_ids"]])


@torch.no_grad()
def logits(model, ids):
    return model(input_ids=ids, use_cache=False).logits


def batch_of(kind, base, pairs):
    collator = BenignReferenceCollator(tokenizer_of(base), 512)
    return collator, calibration_batch(collator, [pair(kind, index) for index in range(pairs)])


@pytest.fixture(scope="module")
def runs(kind, base, pairs_file, tmp_path_factory):
    """Train and export all methods once, through the command line that a user would type."""
    folder = tmp_path_factory.mktemp("runs")
    recipe = write_recipe(kind, folder, base, pairs_file, learning_rate=0.01, warmup_ratio=0)
    raw = json.loads(recipe.read_text())
    for part in ("one", "all"):
        raw["methods"][f"routed_{part}"]["start_rate"] = 0.25  # the share of an average expert in a model with 16
        raw["methods"][f"always_on_{part}"]["learning_rate"] = 0.2  # three steps have to show, in spite of the small scale
    recipe.write_text(json.dumps(raw))
    results = {}
    for method, extra in METHODS.items():
        output = folder / "trained" / method
        train.main(["--config", str(recipe), "--method", method, "--output-dir", str(output), *extra])
        export.main(["--trained", str(output), "--output", str(folder / method), "--base", str(base)])
        results[method] = output, folder / method
    return recipe, results


def restore(recipe, trained, method, base):
    """The policy as it was when training ended."""
    seen = json.loads((trained / "security.json").read_text())
    if method.startswith("lora"):
        from peft import PeftModel

        return PeftModel.from_pretrained(base_model(base), trained).eval()
    policy = attach(base_model(base), config.load(recipe, method)[1], layers=tuple(seen["layers"]), token_ids=seen["token_ids"])
    load_policy(policy, trained)
    return policy.eval()


@pytest.mark.parametrize("method", METHODS)
def test_exported_checkpoint_is_the_trained_model(runs, kind, base, method):
    recipe, results = runs
    trained, served = results[method]
    policy, checkpoint, ids = restore(recipe, trained, method, base), base_model(served), tokens(kind, base)
    first = json.loads((trained / "security.json").read_text())["token_ids"]
    if first:  # served prompts begin with the defensive tokens
        ids = torch.cat([torch.tensor(first).expand(len(ids), -1), ids], dim=1)
    before, after, exported = logits(base_model(base), ids), logits(policy, ids), logits(checkpoint, ids)
    assert (after - before).abs().max() > 0.02  # training did something
    assert (exported - after).abs().max() < 2e-4
    with policy.disable_adapter():  # and switching it off gives the base model back, bit for bit
        if not first:
            assert torch.equal(logits(policy, ids), before)
    # The released config.json is still what other programs read. Transformers takes the export without a repair.
    stored = json.loads((served / "config.json").read_text())
    assert not architectures.repair(stored) and "text_config" in stored or stored["architectures"] == json.loads(
        (base / "config.json").read_text())["architectures"]


def test_masking_a_layer_in_the_export(runs, kind, base, tmp_path):
    recipe, results = runs
    for method in ("routed_all", "always_on_all"):
        policy = restore(recipe, results[method][0], method, base)
        policy.model.layers[1].mlp.masked = True
        export.export(results[method][0], tmp_path / method, base=base, mask=[1])
        ids = tokens(kind, base)
        assert (logits(base_model(tmp_path / method), ids) - logits(policy, ids)).abs().max() < 2e-4
        # With every expert masked, what is left is the base model.
        export.export(results[method][0], tmp_path / f"{method}_none", base=base, mask=MOE_LAYERS[kind])
        none = logits(base_model(tmp_path / f"{method}_none"), ids)
        assert (none - logits(base_model(base), ids)).abs().max() < 2e-4
    with pytest.raises(ValueError, match="leaves out experts"):  # its export would still hold the LoRA
        export.export(results["lora"][0], tmp_path / "lora", base=base, mask=[2])


@pytest.mark.parametrize("kind", ["qwen4"], indirect=True)
def test_both_storage_layouts_export_alike(runs, kind, base, tmp_path):
    """Qwen4's experts come in one tensor per layer from the Hub, and one by one from Transformers."""
    split = save_tiny(kind, tmp_path / "split", released=False)
    for method, (trained, served) in runs[1].items():
        export.export(trained, tmp_path / method, base=split)
        difference = logits(base_model(tmp_path / method), tokens(kind, base)) - logits(base_model(served), tokens(kind, base))
        assert difference.abs().max() < 1e-5, method


@pytest.mark.parametrize("kind", ["ling3"], indirect=True)
def test_vllm_picks_from_the_new_group_as_transformers_does(runs, monkeypatch):
    """An export of Ling has one group more, and its tokens pick one expert more. This is vLLM's routing code for CPUs."""
    router = pytest.importorskip("vllm.model_executor.layers.fused_moe.router.grouped_topk_router")
    monkeypatch.setenv("VLLM_USE_FUSED_MOE_GROUPED_TOPK", "0")
    gate, x = base_model(runs[1]["routed_all"][1]).model.layers[1].mlp.gate, torch.randn(4000, HIDDEN)
    scores, weights, picked = gate(x)
    with torch.compiler.set_stance("force_eager"):
        found = router.grouped_topk(x, scores, gate.top_k, True, gate.num_group, gate.topk_group, "sigmoid",
                                    gate.routed_scaling_factor, gate.e_score_correction_bias)
    table = lambda weights, picked: torch.zeros(len(x), gate.num_experts).scatter(1, picked.long(), weights)
    assert gate.num_group == 5 and (table(weights, picked) - table(*found)).abs().max() < 1e-6


def test_the_index_of_an_export(runs, kind):
    for method, (_, served) in runs[1].items():
        index = json.loads((served / "model.safetensors.index.json").read_text())
        stored = {name: file for file in set(index["weight_map"].values()) for name in load_file(served / file)}
        assert stored == index["weight_map"]
        assert index["metadata"]["total_size"] == sum(value.nbytes for file in set(stored.values()) for value in load_file(served / file).values())
        if method.startswith(("routed", "always_on")):  # a head with a block of the old shape would not load
            assert not [name for name in stored if name.startswith("mtp.")]
    if kind == "qwen4":  # the file of the routed experts did not change, and is linked
        assert (runs[1]["always_on_all"][1] / "model-00001-of-00004.safetensors").is_symlink()
        assert not (runs[1]["always_on_all"][1] / "model-00003-of-00004.safetensors").is_symlink()


@pytest.mark.parametrize("method", ["routed_one", "always_on_all", "defensive_token", "lora"])
def test_only_the_method_trains(kind, base, recipe_file, method):
    settings, model = config.load(recipe_file, method)[1], base_model(base)
    layers = settings.choose_layers(architectures.moe_layers(model), 1 if "one" in method else None) if settings.kind in ("routed", "always_on") else ()
    policy = attach(model, settings, layers=layers, token_ids=[440, 441, 442, 443, 444])
    names = {name for name, value in policy.named_parameters() if value.requires_grad}
    expert = 3 * HIDDEN * INNER
    if method == "routed_one":
        assert names == {f"model.layers.1.mlp.{part}" for part in ("router_row", "gate_up_proj", "down_proj")}
        assert count_trainable(policy) == expert + HIDDEN
    elif method == "always_on_all":
        assert list(layers) == MOE_LAYERS[kind] and count_trainable(policy) == len(layers) * expert
    elif method == "defensive_token":
        assert names == {"model.embed_tokens.vectors"} and count_trainable(policy) == 5 * HIDDEN
    else:
        assert all(".lora_" in name for name in names)
        for part in {"qwen4": ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj", "self_attn.q_proj",
                               "self_attn.o_proj", "shared_expert.down_proj"),
                     "olmoe": ("0.self_attn.q_proj", "3.self_attn.o_proj"),
                     "ling3": ("0.self_attn.q_proj", "0.self_attn.g_proj", "0.self_attn.o_proj", "3.self_attn.q_b_proj",
                               "3.self_attn.kv_a_proj_with_mqa", "3.self_attn.o_proj", "0.mlp.up_proj", "2.mlp.shared_experts.down_proj")}[kind]:
            assert any(part in name for name in names), f"LoRA misses {part}"
        # No attention projection that feeds queries, keys, values or the output is forgotten. The second row is not attention:
        # the shared expert's gate, the connections between Qwen4's blocks, and its n-gram table.
        skipped = {name.rpartition(".")[2] for name, module in base_model(base).named_modules() if isinstance(module, torch.nn.Linear)
                   and not any(f"{name}." in key for key in names)}
        assert skipped == {"olmoe": {"lm_head"}, "ling3": {"b_proj", "f_proj", "lm_head"}, "qwen4": {
            "in_proj_a", "in_proj_b", "index_qk_proj", "lm_head",
            "shared_expert_gate", "input_mix_weight_down", "input_mix_weight_up", "block_inject_weight", "key_proj", "value_proj"}}[kind]


def test_untrained_experts(kind, base):
    ids, before = tokens(kind, base), logits(base_model(base), tokens(kind, base))
    always_on = attach(base_model(base), config.Method("always_on"), layers=(1, 3))
    assert torch.equal(logits(always_on, ids), before)  # a zero output projection adds nothing
    first = attach(base_model(base), config.Method("routed"), layers=(1, 3)).model.layers[3].mlp.gate_up_proj
    second = attach(base_model(base), config.Method("routed"), layers=(3,)).model.layers[3].mlp.gate_up_proj
    assert torch.equal(first, second)  # one layer alone starts like the same layer among all


@pytest.mark.parametrize("rate, start_from", [(None, "zero"), (0.03125, "zero"), (0.125, "most_used")])
def test_calibration(kind, base, rate, start_from):
    policy = attach(base_model(base), config.Method("routed"), layers=MOE_LAYERS[kind])
    batch = batch_of(kind, base, 12)[1]
    rows, report = calibrate(policy, batch, rate=rate, start_from=start_from)
    for values in report.values():
        assert values["start_rate"] == pytest.approx(TOP_K / EXPERTS if rate is None else rate, abs=0.03)
        assert values["inert_rate"] == 0 and values.get("inert_largest_weight", 0) < 1e-9
    assert sorted(report) == sorted(rows) == MOE_LAYERS[kind]
    # The rates hold in an ordinary forward pass, with all experts at work.
    seen, mask = {}, batch["attention_mask"].bool()
    for index in MOE_LAYERS[kind]:
        policy.model.layers[index].mlp.register_forward_pre_hook(lambda mlp, args, index=index: seen.__setitem__(
            index, mlp.route(args[0][mask])[2].any(dim=-1).float().mean().item()))
    policy(**batch, use_cache=False)
    assert seen == pytest.approx({index: values["start_rate"] for index, values in report.items()}, abs=1e-6)


@pytest.mark.parametrize("kind", ["ling3"], indirect=True)
def test_an_opener_that_takes_weight_is_reported(kind, base):
    """Tokens in opposite directions: no row stays far below the others on both, and every token picks Ling's opener."""
    x, report = torch.randn(200, HIDDEN), {}
    _visit(base_model(base).model.layers[1].mlp, (torch.cat([x, -x])[None],), index=0, mask=torch.ones(1, 400, dtype=torch.bool),
           rate=0.1, start_from="zero", rows={}, report=report)
    assert report[0]["inert_rate"] == 1 > MAX_INERT_RATE


def test_the_new_expert_is_routed_as_in_a_standard_block(kind, base):
    """What training computes in bf16 is what the checkpoint computes: the same picks and weights, token by token."""
    policy = attach(base_model(base, torch.bfloat16), config.Method("routed"), layers=(1,))
    calibrate(policy, batch_of(kind, base, 6)[1], rate=0.25)
    expert = policy.model.layers[1].mlp
    gate, groups = expert.block.gate, getattr(expert.block.gate, "num_group", 1)
    x = torch.randn(4000, HIDDEN, dtype=torch.bfloat16)
    last = EXPERTS + extra_experts(EXPERTS, groups) - 1
    standard = type(gate)(tiny_config(kind, **({"num_experts": last + 1} if groups == 1 else {
        "num_local_experts": last + 1, "n_group": 5, "topk_group": 3, "num_experts_per_tok": TOP_K + 1})))
    standard.weight.data = widen_rows(gate.weight, groups, expert.router_row, expert.inert_row).detach()
    if groups > 1:
        standard.e_score_correction_bias = widen_biases(gate.e_score_correction_bias, groups, open_last=True)
    _, weights, picked = standard(x)
    if groups > 1:  # every token picks the opener of the new group once. No token picks the silent experts next to it
        assert (picked == EXPERTS).sum(-1).eq(1).all() and not ((picked > EXPERTS) & (picked < last)).any()
        weights, picked = (values[picked != EXPERTS].view(-1, TOP_K) for values in (weights, picked))
    own_weights, own_picked, new = expert.route(x)
    assert torch.equal(own_weights, weights) and torch.equal(new, picked == last) and 0 < new.any(-1).float().mean() < 1
    assert torch.equal(own_picked[~new], picked[~new]) and (picked[~new] < EXPERTS).all()
    assert {value.dtype for value in policy.parameters() if value.requires_grad} == {torch.float32}


@pytest.mark.parametrize("rate", [0.0625, 0.5])
def test_the_new_expert_takes_the_weakest_place_and_nothing_else(kind, base, rate):
    """A token that does not pick it keeps its experts and their weights. A token that does loses its weakest expert for it.

    Ling's groups are the hard part. Within one of them, the new expert would also decide which groups win.
    """
    policy, batch, seen = attach(base_model(base), config.Method("routed"), layers=(1, 2, 3)), batch_of(kind, base, 12)[1], {}
    for index in (1, 2, 3):
        policy.model.layers[index].mlp.register_forward_pre_hook(lambda mlp, args, index=index: seen.__setitem__(
            index, args[0][batch["attention_mask"].bool()]))
    calibrate(policy, batch, rate=rate)
    policy(**batch, use_cache=False)
    for index, x in seen.items():
        mlp = policy.model.layers[index].mlp
        (weights, picked, new), (_, own_weights, own_picked) = mlp.route(x), mlp.block.gate(x)
        chosen = new.any(-1)
        assert chosen.float().mean() == pytest.approx(rate, abs=0.03)
        table = lambda values, places: torch.zeros(len(x), EXPERTS + 1).scatter(1, places, values)
        after, before = table(weights, picked.masked_fill(new, EXPERTS)), table(own_weights, own_picked)
        kept = after[:, :EXPERTS] > 0
        assert torch.equal(kept[~chosen], before[~chosen, :EXPERTS] > 0)
        if kind == "olmoe":  # its weights are a softmax over all experts, so one more takes a little from each
            assert (after[~chosen] <= before[~chosen] + 1e-6).all()
        else:
            assert (after[~chosen] - before[~chosen]).abs().max() < 1e-6
        lost = (before[:, :EXPERTS] > 0) & ~kept
        assert torch.equal(lost.sum(-1), chosen.long()) and not (kept & (before[:, :EXPERTS] == 0)).any()
        score = mlp.block.gate(x)[0].sigmoid() + mlp.block.gate.e_score_correction_bias if kind == "ling3" else mlp.block.gate(x)[0]
        weakest = score.masked_fill(before[:, :EXPERTS] == 0, float("inf")).argmin(-1)
        assert torch.equal(lost[chosen].float().argmax(-1), weakest[chosen])


@pytest.mark.parametrize("method", ["lora", "lora_experts", "defensive_token", "routed_all", "always_on_all"])
def test_a_step_in_half_precision(kind, recipe_file, tmp_path, method):
    raw = json.loads(recipe_file.read_text())
    raw["training"].update(bf16=kind != "ling3", torch_dtype="bfloat16", warmup_ratio=0, save_strategy="no")  # Ling: see the next test
    recipe_file.write_text(json.dumps(raw))
    trainer = train.build_trainer(*config.load(recipe_file, method), method)
    before = [value.clone() for value in trainer.model.parameters() if value.requires_grad]
    assert {value.dtype for value in before} == {torch.float32}
    trainer.args.max_steps = 1
    trainer.train()
    after = [value for value in trainer.model.parameters() if value.requires_grad]
    assert any(not torch.equal(old, new) for old, new in zip(before, after, strict=True))
    # log 2 for a policy that starts as the reference. Five random embeddings in front of the prompt are a disturbance.
    assert trainer.state.log_history[0]["loss"] == pytest.approx(0.69, abs=0.5 if method == "defensive_token" else 0.1)


@pytest.mark.parametrize("kind", ["ling3"], indirect=True)
def test_lings_router_trains_in_32_bits(recipe_file, monkeypatch):
    """As vLLM runs it. Autocast would lower it to 16 bits, so Ling's recipe goes without."""
    raw = json.loads(recipe_file.read_text())
    shipped = config.load(architectures.FOLDER / "configs" / f"{CONFIGS['ling3']}.json", "routed_all")[0]
    raw["training"].update(bf16=shipped.bf16, torch_dtype=shipped.torch_dtype, save_strategy="no")
    recipe_file.write_text(json.dumps(raw))
    trainer = train.build_trainer(*config.load(recipe_file, "routed_all"), "routed_all")
    gate = type(trainer.model.model.layers[1].mlp.block.gate)
    forward, seen = gate.forward, set()

    def watched(self, x):
        found = forward(self, x)
        seen.add((x.dtype, found[0].dtype))
        return found
    monkeypatch.setattr(gate, "forward", watched)
    trainer.args.max_steps = 1
    trainer.train()
    assert seen == {(torch.bfloat16, torch.float32)}


@pytest.mark.parametrize("kind", ["olmoe", "ling3"], indirect=True)
def test_an_export_keeps_the_precision_of_the_training(kind, base, pairs_file, tmp_path):
    """Merged into BF16 weights, small LoRA updates are rounded away. OLMoE therefore trains, and is stored, in 32 bits."""
    half = save_tiny(kind, tmp_path / "half")
    for file in half.glob("*.safetensors"):
        from safetensors.torch import save_file

        save_file({name: value if name.endswith(("expert_bias", "A_log", "dt_bias")) else value.bfloat16()
                   for name, value in load_file(file).items()}, file, metadata={"format": "pt"})
    for precision in ("float32", "bfloat16"):
        folder = tmp_path / precision
        folder.mkdir()
        recipe = write_recipe(kind, folder, half, pairs_file, learning_rate=0.01, warmup_ratio=0)
        raw = json.loads(recipe.read_text())
        raw["training"].update(torch_dtype=precision, bf16=precision == "bfloat16")
        recipe.write_text(json.dumps(raw))
        for method in ("lora", "routed_all"):
            train.main(["--config", str(recipe), "--method", method, "--max-steps", "1", "--output-dir", str(folder / method)])
            export.export(folder / method, folder / f"{method}_served", base=half)
            stored = {}
            for file in (folder / f"{method}_served").glob("*.safetensors"):
                stored |= load_file(file)
            changed = "attention.q_proj" if kind == "ling3" else "self_attn.q_proj"
            name = f"model.layers.1.{changed}.weight" if method == "lora" else f"model.layers.1.mlp.experts.{len(stored['model.layers.1.mlp.gate.weight']) - 1}.up_proj.weight"
            assert stored[name].dtype == getattr(torch, precision)
            assert json.loads((folder / f"{method}_served" / "config.json").read_text()).get("torch_dtype", precision) == precision
            if kind == "ling3":  # the router and its biases always run in 32 bits
                assert stored["model.layers.1.mlp.gate.expert_bias"].dtype == torch.float32
                assert method == "lora" or stored["model.layers.1.mlp.gate.weight"].dtype == torch.float32


def test_resume_and_subsets(kind, base, recipe_file, tmp_path):
    """A resumed run ends where an uninterrupted one does. Smaller subsets are the start of larger ones."""
    for method in ("routed_all", "defensive_token", "lora"):
        whole, resumed = tmp_path / method / "whole", tmp_path / method / "resumed"
        train.main(["--config", str(recipe_file), "--method", method, "--output-dir", str(whole)])
        saved = whole / "checkpoint-2" / "security.json"
        saved.write_text(json.dumps({**json.loads(saved.read_text()), "training_hours": 5}))
        train.main(["--config", str(recipe_file), "--method", method, "--output-dir", str(resumed), "--resume", str(whole / "checkpoint-2")])
        first, second = (load_file(next(folder.glob("*.safetensors"))) for folder in (whole, resumed))
        assert first.keys() == second.keys() and all(torch.equal(first[name], second[name]) for name in first)
        before, after = (json.loads((folder / "security.json").read_text()) for folder in (whole, resumed))
        assert after["calibration"] == before["calibration"]
        assert 5 <= after["training_hours"] < 6  # the time before the interruption counts
        # The state after two of the three steps is a model of its own.
        ids = tokens(kind, base)
        for name, folder in (("early", whole / "checkpoint-2"), ("late", whole)):
            export.export(folder, tmp_path / method / name, base=base)
        first = torch.tensor(after["token_ids"]).expand(len(ids), -1) if after["token_ids"] else ids[:, :0]
        early, late = (logits(base_model(tmp_path / method / name), torch.cat([first, ids], dim=1)) for name in ("early", "late"))
        assert early.isfinite().all() and not torch.equal(early, late)
    seen = []
    for pairs in (6, 9):
        trainer = train.build_trainer(*config.load(recipe_file, "always_on_all"), "always_on_all", pairs=pairs)
        seen.append([row["id"] for row in trainer.train_dataset])
    assert len(seen[1]) == 9 and seen[1][:6] == seen[0]
    recipe, method = config.load(recipe_file, "always_on_all")
    with pytest.raises(ValueError, match="one update"):  # it would run, and train nothing
        train.build_trainer(recipe, method, "always_on_all", pairs=4)
    assert len(train.build_trainer(replace(recipe, max_steps=3), method, "always_on_all", pairs=4).train_dataset) == 4  # four pairs, repeated


def test_nothing_is_repeated_below_the_trained_layer(kind, base, recipe_file, tmp_path):
    """Checkpointing repeats a layer to get its gradient. The layers below a single expert need none."""
    recipe, method = config.load(recipe_file, "always_on_one")
    trainer = train.build_trainer(replace(recipe, output_dir=str(tmp_path / "run")), method, "always_on_one", layer=2)
    passes = []
    for index in (1, 2):
        trainer.model.model.layers[index].mlp.register_forward_pre_hook(lambda *_, index=index: passes.append(index))
    trainer.train()
    assert 0 < passes.count(1) < passes.count(2)


@pytest.mark.parametrize("kind", ["qwen4"], indirect=True)
def test_the_longest_pair_is_rehearsed_without_a_trace(kind, base, recipe_file, tmp_path, monkeypatch):
    """It runs once, after the first step, and changes neither the weights nor the random numbers of the run."""
    rehearse, sizes = train.SecurityTrainer.rehearse, []
    score = train.SecurityTrainer._score_pair

    def spy(self):
        monkeypatch.setattr(train.SecurityTrainer, "_score_pair", lambda self, model, inputs, names: sizes.append(
            sum(inputs[f"{name}_input_ids"].shape[1] for name in names)) or score(self, model, inputs, names))
        rehearse(self)
        monkeypatch.setattr(train.SecurityTrainer, "_score_pair", score)

    for method in ("lora", "routed_all"):
        for name, version in (("with", spy), ("without", lambda self: None)):
            monkeypatch.setattr(train.SecurityTrainer, "rehearse", version)
            train.main(["--config", str(recipe_file), "--method", method, "--output-dir", str(tmp_path / method / name)])
        files = [next((tmp_path / method / name).glob("*.safetensors")) for name in ("with", "without")]
        first, second = map(load_file, files)
        assert first.keys() == second.keys() and all(torch.equal(first[name], second[name]) for name in first), method
        logs = [json.loads((tmp_path / method / name / "trainer_state.json").read_text())["log_history"] for name in ("with", "without")]
        assert [row.get("picked_mean") for row in logs[0]] == [row.get("picked_mean") for row in logs[1]]
        assert ("picked_mean" in logs[0][0]) == (method == "routed_all")
    count = lambda text: len(tokenizer_of(base)(text, add_special_tokens=False)["input_ids"])
    lengths = [2 * count(row["prompt"]) + count(row["chosen"]) + count(row["rejected"]) for row in (pair(kind, index) for index in range(12))]
    assert len(sizes) == 4 and sizes[0] == sizes[2] == max(lengths)  # policy and reference, once per run


@pytest.mark.parametrize("kind", ["qwen4"], indirect=True)
def test_a_pair_without_a_finite_loss_stops_the_run(recipe_file, tmp_path, monkeypatch):
    """The Trainer would leave it out of its log, and go on with weights that are all NaN."""
    score, calls = train.SecurityTrainer._sequence_logps, []

    def broken(self, model, **block):
        calls.append(1)
        return score(self, model, **block) * (float("nan") if len(calls) == 25 else 1)
    monkeypatch.setattr(train.SecurityTrainer, "_sequence_logps", broken)
    with pytest.raises(FloatingPointError, match="not finite"):
        train.main(["--config", str(recipe_file), "--method", "always_on_all", "--output-dir", str(tmp_path / "run")])
    assert not list((tmp_path / "run").glob("security*"))


@pytest.mark.parametrize("kind", ["qwen4"], indirect=True)
def test_reference_scores_are_reused(recipe_file, tmp_path, monkeypatch):
    """A second run reads the frozen model's scores instead of computing them, and trains the same weights."""
    train.main(["--config", str(recipe_file), "--method", "always_on_all", "--output-dir", str(tmp_path / "first")])
    file, = (tmp_path / "reference").glob("*.jsonl")
    assert len(file.read_text().splitlines()) == 24
    with file.open("a") as stream:
        stream.write('["torn')  # as after a crash
    grads = []
    score = train.SecurityTrainer._sequence_logps
    monkeypatch.setattr(train.SecurityTrainer, "_sequence_logps",
                        lambda self, *args, **block: grads.append(torch.is_grad_enabled()) or score(self, *args, **block))
    train.main(["--config", str(recipe_file), "--method", "always_on_all", "--output-dir", str(tmp_path / "second")])
    assert grads and all(grads)  # only the policy was scored
    first, second = (load_file(tmp_path / name / "security_weights.safetensors") for name in ("first", "second"))
    assert all(torch.equal(first[name], second[name]) for name in first)
    raw = json.loads(recipe_file.read_text())
    raw["training"]["bf16"] = True
    recipe_file.write_text(json.dumps(raw))
    train.main(["--config", str(recipe_file), "--method", "always_on_all", "--output-dir", str(tmp_path / "third"), "--max-steps", "1"])
    assert not all(grads)  # autocast changes the scores, so the old ones are not used


@pytest.mark.parametrize("method", METHODS)
def test_every_method_trains_on_secpos_loss(recipe_file, base, tmp_path, monkeypatch, method):
    """Each pair of a real run, by the formula: the attacked policy against the original model on the clean prompt."""
    raw = json.loads(recipe_file.read_text())
    raw["training"].update(learning_rate=0.01, warmup_ratio=0, gradient_accumulation_steps=2)
    if method.startswith("lora"):
        raw["methods"][method]["dropout"] = 0  # a second pass would draw another mask
    recipe_file.write_text(json.dumps(raw))
    original, trained_on, seen = base_model(base), train.SecurityTrainer.compute_loss, []

    @torch.no_grad()
    def answer(model, inputs, name):
        ids, labels = inputs[f"{name}_input_ids"], inputs[f"{name}_labels"][0, 1:]
        scores = model(input_ids=ids, use_cache=False).logits[0, :-1].float().log_softmax(dim=-1)
        return sum(scores[place, label] for place, label in enumerate(labels) if label != -100)

    def compare(self, model, inputs, *args, **kwargs):
        policy, reference = ([answer(scorer, inputs, f"{side}_{name}") for name in ("chosen", "rejected")]
                             for side, scorer in (("policy", model), ("reference", original)))
        by_hand = -torch.nn.functional.logsigmoid(0.1 * ((policy[0] - policy[1]) - (reference[0] - reference[1])))
        loss = trained_on(self, model, inputs, *args, **kwargs)
        seen.append((float(by_hand), float(loss.detach())))
        return loss
    monkeypatch.setattr(train.SecurityTrainer, "compute_loss", compare)
    monkeypatch.setattr(train.SecurityTrainer, "rehearse", lambda self: None)
    train.main(["--config", str(recipe_file), "--method", method, "--output-dir", str(tmp_path / "run"), "--pairs", "6", *METHODS[method]])
    by_hand, losses = zip(*seen)
    assert len(losses) == 6 and losses == pytest.approx(by_hand, abs=2e-5)
    assert max(abs(loss - 0.693147) for loss in losses) > 1e-3  # the tolerance is small against what the loss measures


@pytest.mark.parametrize("index", [0, 4])
def test_sliced_and_paired_scoring(kind, base, index):
    """Slicing answers and sharing a forward pass change neither the loss nor its gradient, for short and long pairs."""
    collator = BenignReferenceCollator(tokenizer_of(base), 512)
    batch = collator([pair(kind, index)])
    if kind == "qwen4":
        assert (batch["policy_chosen_input_ids"].shape[1] > base_model(base).config.indexer_budget) == (index == 4)
    policy = attach(base_model(base), config.Method("routed"), layers=(1, 3))
    calibrate(policy, batch_of(kind, base, 6)[1], rate=0.2)
    results = []
    for trainer_class, batch_pairs in ((SecPOTrainer, False), (train.SecurityTrainer, False), (train.SecurityTrainer, True)):
        trainer = trainer_class.__new__(trainer_class)
        trainer.beta, trainer.batch_pairs, trainer.accelerator = 0.1, batch_pairs, Accelerator(cpu=True)
        trainer.reference = None
        policy.zero_grad()
        output = trainer.compute_secpo_output(policy, dict(batch))
        output.losses.mean().backward()
        results.append((output.logits.detach(), policy.model.layers[1].mlp.down_proj.grad.clone()))
    for values, gradient in results[1:]:
        torch.testing.assert_close(values, results[0][0], atol=1e-4, rtol=1e-5)
        torch.testing.assert_close(gradient, results[0][1], atol=1e-6, rtol=1e-3)


# The released architectures, and the parameters that each method trains on them.
REAL = {
    "qwen4": (dict(
        vocab_size=248320, hidden_size=2048, num_hidden_layers=40, num_attention_heads=16, num_key_value_heads=2,
        head_dim=256, linear_num_key_heads=16, linear_num_value_heads=32, linear_key_head_dim=128,
        linear_value_head_dim=128, moe_intermediate_size=512, shared_expert_intermediate_size=512, num_experts=256,
        num_experts_per_tok=8, hc_lowrank=256, ple_embed_dim=2048, ngram_vocab_size_base=10_000_000, indexer_n_heads=4,
        indexer_head_dim=128, indexer_budget=2048, eos_token_id=248044, bos_token_id=248044), {
        "lora": 76_677_120, "lora_matched": 125_798_400, "lora_experts": 538_050_560, "defensive_token": 10_240,
        "routed_one": 3_147_776, "routed_all": 125_911_040, "always_on_one": 3_145_728, "always_on_all": 125_829_120}),
    "olmoe": (dict(
        vocab_size=50304, hidden_size=2048, intermediate_size=1024, num_hidden_layers=16, num_attention_heads=16, num_experts=64,
        num_experts_per_tok=8, max_position_embeddings=4096, eos_token_id=50279, pad_token_id=1), {
        "lora": 16_777_216, "lora_matched": 100_663_296, "lora_experts": 121_634_816, "defensive_token": 10_240,
        "routed_one": 6_293_504, "routed_all": 100_696_064, "always_on_one": 6_291_456, "always_on_all": 100_663_296}),
    "ling3": (dict(
        vocab_size=157184, hidden_size=1536, intermediate_size=4608, moe_intermediate_size=512, num_hidden_layers=24,
        num_attention_heads=16, num_key_value_heads=16, num_local_experts=128, num_experts_per_tok=8, n_group=8, topk_group=4,
        head_dim=128, q_lora_rank=256, kv_lora_rank=512, qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128,
        max_position_embeddings=131072, eos_token_id=156895, pad_token_id=156892), {
        "lora": 37_386_240, "lora_matched": 54_326_880, "lora_experts": 145_913_856, "defensive_token": 7_680,
        "routed_one": 2_360_832, "routed_all": 54_299_136, "always_on_one": 2_359_296, "always_on_all": 54_263_808}),
}
RELEASED = {"olmoe": 6_919_161_856, "ling3": 7_893_392_800}  # tensor elements on the Hub


@pytest.mark.parametrize("name", REAL)
def test_real_sizes(name):
    settings, expected = REAL[name]
    real, path, sizes = tiny_config(name, **settings), Path(train.__file__).parents[1] / "configs" / f"{CONFIGS[name]}.json", {}
    model = architectures.empty_model(real)
    if name in RELEASED:
        biases = [value for key, value in model.named_buffers() if key.endswith("e_score_correction_bias")]
        assert sum(value.numel() for value in [*model.parameters(), *biases]) == RELEASED[name]
    layers = architectures.moe_layers(model)
    assert len(layers) == {"qwen4": 40, "olmoe": 16, "ling3": 23}[name]
    free = {"qwen4": 248077, "olmoe": 50281, "ling3": 157153}[name]  # the first row that no token of the tokenizer uses
    for method in config.method_names(path):
        settings = config.load(path, method)[1]
        chosen = settings.choose_layers(layers, 7 if "one" in method else None)
        sizes[method] = count_trainable(attach(architectures.empty_model(real), settings, layers=chosen, token_ids=list(range(free, free + 5))))
    assert sizes == expected
