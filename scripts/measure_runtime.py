#!/usr/bin/env python3
"""Compare response scoring and a training step with a previous checkout."""
import argparse
import hashlib
import json
from dataclasses import replace
import importlib.util
from importlib import import_module
from pathlib import Path
from statistics import median
import sys
import time

import torch
from transformers import LlamaConfig, LlamaForCausalLM
from peft import LoraConfig, get_peft_model


def load(root, package):
    spec = importlib.util.spec_from_file_location(package, root / "src/secpo/__init__.py")
    module = sys.modules[package] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Original __init__ resolves absolute "secpo" imports lazily. Load the
    # trainer by its qualified name to keep both versions isolated.
    trainer = import_module(f"{package}.trainer")
    assert Path(trainer.__file__).resolve() == root / "src/secpo/trainer.py"
    assert trainer.sequence_logps.__module__ == f"{package}.loss"
    return trainer


def compare(name, run, versions, repeats, sync):
    scores = [run(module).detach() for module in versions]
    torch.testing.assert_close(*scores, rtol=1e-4, atol=1e-4)
    samples = [[], []]
    for i in range(repeats):
        for index in (i % 2, 1 - i % 2):
            sync()
            start = time.perf_counter()
            run(versions[index])
            sync()
            samples[index].append((time.perf_counter() - start) * 1000)
    old, new = map(median, samples)
    print(f"{name}: {old:.3f} -> {new:.3f} ms ({old / new:.2f}x)")


def training_steps(args, versions, device, sync):
    """Compare identical, independent LoRA updates on one pretrained model."""
    from secpo.training_cli import _load_policy, _load_tokenizer, _load_training_data, load_training_config

    cfg = load_training_config(args.config)
    if cfg.model_parallel_gib is not None:
        raise ValueError("This benchmark uses one device. Use a recipe without model_parallel_gib.")
    if args.data_file is not None:
        cfg = replace(cfg, data_file=str(args.data_file))
    if args.dropout is not None:
        cfg = replace(cfg, lora_dropout=args.dropout)
    accumulation = args.accumulation or cfg.gradient_accumulation_steps
    torch.manual_seed(1201)
    if args.memory is not None:
        torch.cuda.set_per_process_memory_fraction(args.memory, device.index)
        free, total = torch.cuda.mem_get_info(device)
        if free < total * args.memory + args.reserve_gib * 2**30:
            raise RuntimeError("Not enough free GPU memory for the requested budget and reserve")

    tokenizer = _load_tokenizer(cfg)
    dataset = _load_training_data(cfg, tokenizer)
    collators = [
        import_module(f"{module.__package__}.data").BenignReferenceCollator(
            tokenizer, cfg.max_length, cfg.max_prompt_length, cfg.append_eos
        ) for module in versions
    ]
    data, lengths = [], []
    for example in dataset:
        row = [example]
        batch = collators[1](row)
        widths = [t.size(1) for k, t in batch.items() if k.endswith("input_ids")]
        if args.ceiling is not None and max(widths) > args.ceiling:
            continue
        torch.testing.assert_close(batch, collators[0](row), rtol=0, atol=0)
        data.append(row)
        lengths.append(widths)
        if len(data) == args.limit:
            break
    if not data:
        raise ValueError("No preference pairs fit the sequence ceiling")
    print(torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu', torch.__version__, cfg.model_name_or_path, cfg.model_revision)
    print("examples", len(data), "sha256", hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest())
    print("lengths", lengths, "dropout", cfg.lora_dropout, "accumulation", accumulation, flush=True)

    model = _load_policy(cfg).to(device).train()
    if cfg.gradient_checkpointing:
        enable = getattr(model, "activation_checkpointing_enable", None) or model.gradient_checkpointing_enable
        enable({"use_reentrant": cfg.gradient_checkpointing_use_reentrant})
    params = [p for p in model.parameters() if p.requires_grad]
    initial = [p.detach().to('cpu', copy=True) for p in params]
    opt = torch.optim.AdamW(params, lr=cfg.learning_rate, foreach=True, fused=False)
    methods = ["baseline", "separate"] + (["both"] if args.batch_pairs else [])

    def run(method, rows, seed):
        version = int(method != "baseline")
        collate = collators[version]
        trainer = object.__new__(versions[version].SecPOTrainer)
        trainer.beta, trainer.batch_pairs = cfg.beta, method == "both"
        # Restore adapter, moments, step counters and dropout RNG outside timing.
        with torch.no_grad():
            for p, original in zip(params, initial, strict=True):
                p.copy_(original, non_blocking=True)
            for state in opt.state.values():
                for value in state.values():
                    value.zero_()
        opt.zero_grad(set_to_none=True)
        torch.manual_seed(seed)
        if device.type == "cuda" and torch.cuda.mem_get_info(device)[0] < args.reserve_gib * 2**30:
            raise RuntimeError("GPU memory is below the requested reserve")
        sync()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        losses = []
        for row in rows:
            inputs = {k: v.to(device, non_blocking=True) for k, v in collate(row).items()}
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg.bf16):
                result = trainer.compute_secpo_output(model, inputs)
                loss = result.losses.mean()
            (loss / len(rows)).backward()
            losses.append(torch.stack([loss.detach(), result.logits.mean().detach(),
                                       result.chosen_rewards.mean(), result.rejected_rewards.mean()]))
            del result, loss
        norm = torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm or float("inf"))
        opt.step()
        sync()
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None
        return dict(seconds=elapsed, peak_gib=peak,
                    losses=torch.stack(losses).cpu().tolist(), gradnorm=float(norm))

    samples = {m: [] for m in methods}
    for method in methods:
        run(method, data[:1], 42)
    for trial in range(args.repeats):
        for j in range(0, len(data), accumulation):
            shift = trial % len(methods)
            order = methods[shift:] + methods[:shift]
            if (trial // len(methods) + j // accumulation) % 2:
                order.reverse()
            for method in order:
                record = run(method, data[j:j + accumulation], trial * 100 + j)
                samples[method].append(record)
                print(json.dumps(dict(method=method, trial=trial, start=j, **record), allow_nan=False), flush=True)
    baseline = sum(r["seconds"] for r in samples["baseline"])
    for method, records in samples.items():
        times = [r["seconds"] for r in records]
        print(json.dumps(dict(method=method, median_s=median(times), total_s=sum(times),
                              peak_gib=max(r["peak_gib"] for r in records) if device.type == "cuda" else None, speedup=baseline / sum(times))))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--original", type=Path, required=True)
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--repeats", type=int, default=11)
    cli.add_argument("--response", type=int, default=16)
    full = cli.add_argument_group("Pretrained benchmark (one pair per microbatch, AdamW foreach)")
    full.add_argument("--config", type=Path, help="Offline training recipe. Omit for the tiny Llama benchmark.")
    full.add_argument("--data-file", type=Path, help="Prepared pairs, defaults to the recipe path")
    full.add_argument("--limit", type=int, default=8, help="Maximum number of examples")
    full.add_argument("--ceiling", type=int, help="Exclude pairs above this token count in any sequence")
    full.add_argument("--dropout", type=float, help="Override the recipe LoRA dropout")
    full.add_argument("--accumulation", type=int, help="Override gradient accumulation steps")
    full.add_argument("--batch-pairs", action="store_true", help="Also measure combined forwards with different dropout draws")
    full.add_argument("--memory", type=float, help="CUDA allocator fraction, e.g. 0.18")
    full.add_argument("--reserve-gib", type=float, default=0, help="Minimum free GPU memory before each update")
    args = cli.parse_args()
    if args.repeats < 1 or not 0 < args.response < 512:
        cli.error("Use a positive repeat count and 1 to 511 response tokens")
    torch.manual_seed(42)
    device = torch.device(args.device)
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)
    versions = [load(args.original.resolve(), "original_secpo"), load(Path(__file__).resolve().parents[1], "secpo")]
    if args.config:
        if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
            cli.error("Choose --device cpu or an available CUDA device")
        if device.type == "cpu" and (args.memory is not None or args.reserve_gib):
            cli.error("--memory and --reserve-gib require CUDA")
        if any(x is not None and x < 1 for x in (args.accumulation, args.limit, args.ceiling)):
            cli.error("Accumulation, limit and ceiling must be positive")
        if args.dropout is not None and not 0 <= args.dropout <= 1:
            cli.error("Dropout must be between 0 and 1")
        if args.reserve_gib < 0 or (args.memory is not None and not 0 < args.memory <= 1):
            cli.error("Use a non-negative reserve and a memory fraction in (0, 1]")
        return training_steps(args, versions, device, sync)

    cfg = LlamaConfig(vocab_size=32768, hidden_size=128, intermediate_size=256, head_dim=32,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    model = get_peft_model(LlamaForCausalLM(cfg), LoraConfig(r=4, target_modules=["q_proj", "v_proj"])).to(device)
    inputs = {}
    for role in ("policy", "reference"):
        for label in ("chosen", "rejected"):
            ids = torch.randint(0, cfg.vocab_size, (1, 512), device=device)
            labels = ids.clone()
            labels[:, :-args.response] = -100
            inputs[f"{role}_{label}_input_ids"] = ids
            inputs[f"{role}_{label}_attention_mask"] = torch.ones_like(ids)
            inputs[f"{role}_{label}_labels"] = labels

    def step(module):
        trainer = object.__new__(module.SecPOTrainer)
        trainer.beta = 0.1
        model.zero_grad(set_to_none=True)
        loss = trainer.compute_loss(model, inputs)
        loss.backward()
        return loss

    print(f"device={device} threads={torch.get_num_threads()} torch={torch.__version__} "
          f"tokens=512 scored={args.response} repeats={args.repeats} dtype=float32")
    logits = torch.randn(1, 512, cfg.vocab_size, device=device)
    compare("Response log probabilities", lambda m, x=logits: m.sequence_logps(x, labels), versions, args.repeats, sync)
    del logits
    compare("Four forwards + backward", step, versions, args.repeats, sync)


if __name__ == "__main__":
    main()
