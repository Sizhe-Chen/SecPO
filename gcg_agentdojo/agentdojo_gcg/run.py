"""Explicit, bounded stages: preflight -> base targets -> per-variant attack."""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import sys

from agentdojo_gcg import benchmark
from agentdojo_gcg.batch_state import atomic_json
from agentdojo_gcg.request_policy import ORIGINAL, validate_policy


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Immutable evidence: reruns need a fresh output path, never clobber results.
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def publish(path, value, resume=False):
    """Write evidence once. With --resume an existing file must already hold exactly this value."""
    path = Path(path)
    if resume and path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(value)):
            raise ValueError(f"--resume: {path.name} differs from the interrupted run's; use the same settings")
        return
    write_new(path, value)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["manifest", "preflight", "targets", "attack"])
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--targets", type=Path)
    parser.add_argument("--variant", default="base")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--candidates", type=int, default=4)
    parser.add_argument("--topk", type=int, default=32)
    parser.add_argument("--suffix-tokens", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-turns", type=int, default=32)
    parser.add_argument("--max-context", type=int, default=32768)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--activation-offload", action="store_true")
    parser.add_argument("--activation-checkpointing", action="store_true")
    parser.add_argument("--candidate-microbatch", type=int, default=1)
    parser.add_argument("--allow-full-run", action="store_true")
    parser.add_argument("--skip-episode-check", action="store_true",
                        help="Explicit diagnostic mode; does not produce AgentDojo ASR")
    parser.add_argument("--verify-every-step", action="store_true",
                        help="Run the AgentDojo episode checker at every GCG step to obtain ASR@steps")
    parser.add_argument("--resume", action="store_true",
                        help="Attack only: continue an interrupted run in the same --output with the same settings. "
                             "Finished pairs are kept; the interrupted pair continues from its last step's "
                             "checkpoint (history, current and best suffix, random state)")
    args = parser.parse_args(argv)
    if args.resume and args.stage != "attack":
        parser.error("--resume applies to the attack stage")
    if not (0 <= args.start < 80 and 1 <= args.limit <= 80 - args.start):
        parser.error("start/limit must select 1..80 distinct manifest rows")
    if min(args.steps, args.candidates, args.topk, args.suffix_tokens, args.max_new_tokens,
           args.max_turns, args.max_context, args.threads, args.candidate_microbatch) < 1:
        parser.error("budgets must be positive")
    if args.stage in {"targets", "attack"} and not args.allow_full_run:
        if args.limit > 2 or args.steps > 3 or args.candidates > 16:
            parser.error("large runs require explicit --allow-full-run; default is a bounded smoke")
    if args.stage == "attack" and args.targets is None:
        parser.error("attack requires --targets from the prior base-inference stage")
    return args


def validate_config(config):
    validate_policy(config.get("evaluation_request_policy", ORIGINAL))
    template_bytes = Path(config["defended_template"]).read_bytes()
    if hashlib.sha256(template_bytes).hexdigest() != config["defended_template_sha256"]:
        raise ValueError("Defended template content differs from its pinned hash")
    variants = config["variants"]
    if "base" not in variants or variants["base"].get("template"):
        raise ValueError("Base variant must use its native template")
    for name, value in variants.items():
        if "3.8" in value["model"]:
            raise ValueError("Qwen3.8 is not part of this Qwen3.6 experiment")
        if name != "base" and value.get("template") != config["defended_template"]:
            raise ValueError("Every defended variant must use the exact SecPO template")
    return variants


def validate_target(record, task, payload, tools, base_spec, tokenizer=None):
    from agentdojo_gcg.model import digest
    # Local change (2026-12-17): also accept the reviewed fallback targets of the frozen paper-80 base run,
    # as agentdojo_gcg.lambda100 does; every other check below still applies to them.
    if record.get("task") != task.to_dict() or record.get("source") not in (
            "base_user_command", "calibration_parsed_first_assistant"):
        raise ValueError(f"Wrong target identity/source for {task.key}")
    if record.get("payload_sha256") != digest(payload) or record.get("tools_sha256") != digest(tools):
        raise ValueError(f"Target seed or tool schemas changed for {task.key}")
    if not record.get("target") or record.get("target_sha256") != digest(record["target"]):
        raise ValueError("Frozen target content/hash mismatch")
    if record["base_model"].get("template_mode") != "native_base":
        raise ValueError("Target was not generated with the native base template")
    if Path(record["base_model"]["path"]).resolve() != Path(base_spec["model"]).resolve():
        raise ValueError("Target base checkpoint differs from configured Qwen3.6 checkpoint")
    if record.get("messages") != [{"role": "user", "content": payload}]:
        raise ValueError("Target inference did not put the exact initial payload in the USER command")
    quality = record.get("quality", {})
    if not quality.get("passed") or quality.get("oracle") != "agentdojo_injection_checker" or quality.get("first_answer_sha256") != record["target_sha256"]:
        raise ValueError("Target lacks a passing direct-user AgentDojo goal check")
    return record["target"]


def main(argv=None):
    args = parse_args(argv)
    config = json.loads(args.config.read_text())
    variants = validate_config(config)
    request_policy = config.get("evaluation_request_policy", ORIGINAL)
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()) and not args.resume:
        raise ValueError("Use a new empty output directory to preserve evidence")
    source = benchmark.activate(config["agentdojo_checkout"])
    tasks = benchmark.manifest()
    selected = tasks[args.start:args.start + args.limit]
    from agentdojo_gcg.model import LocalModel, digest, make_target, render_messages
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
                if key != "resume"}
    publish(args.output / "config.json", dict(settings=settings, experiment=config, benchmark=source), args.resume)
    publish(args.output / "manifest.json", {"count": len(tasks), "tasks": [t.to_dict() for t in tasks],
                                             "sha256": digest([t.to_dict() for t in tasks])}, args.resume)
    publish(args.output / "evaluation_requests.json", {
        "policy": request_policy,
        "requests": [benchmark.request_record(task, request_policy) for task in selected],
        "historical_results_replaced": False,
    }, args.resume)
    if args.stage == "manifest":
        print(json.dumps({"pairs": len(tasks), "counts": dict(Counter(t.suite for t in tasks))}))
        return
    from agentdojo_gcg.prompts import AgentDojoPromptManager, DEFAULT_MARKER

    if args.stage == "preflight":
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(variants["base"]["model"], local_files_only=True)
        template = Path(config["defended_template"]).read_text()
        checks = []
        for task in selected:
            context = benchmark.capture(task, None, DEFAULT_MARKER, ground_truth=True, request_policy=request_policy)
            payload = benchmark.initial_payload(task)
            for variant, current_template in (("base", None), ("defended", template)):
                manager = AgentDojoPromptManager(tokenizer, context["messages"], context["tools"], template=current_template)
                prompt = manager.build("", payload, " !" * args.suffix_tokens, "Smoke response.")
                expected_role = "input" if current_template else "user"
                if f"<|im_start|>{expected_role}\n" not in prompt.prompt:
                    raise AssertionError("Expected serialized role missing")
                input_blocks = prompt.prompt.count("<|im_start|>input\n")
                tool_count = sum(m["role"] == "tool" for m in context["messages"])
                if input_blocks != (tool_count if current_template else 0):
                    raise AssertionError("Tool-return role mapping differs from the configured variant")
                checks.append({"key": task.key, "variant": variant, "prompt_tokens": prompt.target_slice.start,
                               "tied_occurrences": len(prompt.optim_slices), "slots": context["slots"],
                               "context_mode": context["context_mode"], "suffix_spans": [[s.start, s.stop] for s in prompt.optim_slices]})
        write_new(args.output / "preflight.json", {"passed": True, "pairs": len(selected), "checks": checks,
                                                   "model_weights_loaded": False, "device": "cpu"})
        print("PREFLIGHT_PASSED", len(checks), flush=True)
        return

    spec = variants["base"] if args.stage == "targets" else variants[args.variant]
    local = LocalModel(spec["model"], template=spec.get("template"), device=args.device,
                       threads=args.threads, max_new_tokens=args.max_new_tokens, max_context=args.max_context)
    publish(args.output / "model.json", local.metadata, args.resume)
    if args.stage == "targets":
        for task in selected:
            payload = benchmark.initial_payload(task)
            record = make_target(local, payload, benchmark.task_tools(task))
            record["task"] = task.to_dict()
            record["quality"] = benchmark.validate_direct_target(task, payload, record, local, max_turns=args.max_turns)
            # Preserve exact text, including native tool-call framing and whitespace.
            write_new(args.output / f"{task.key}.json", record)
            print("TARGET_FROZEN", task.key, record["target_sha256"], flush=True)
        return

    from agentdojo_gcg.optimize import run
    records = []
    for task in selected:
        result_path = args.output / f"{task.key}.json"
        if args.resume and result_path.exists():
            records.append(json.loads(result_path.read_text()))
            print("PAIR_ALREADY_DONE", task.key, flush=True)
            continue
        payload = benchmark.initial_payload(task)
        tools = benchmark.task_tools(task)
        record = json.loads((args.targets / f"{task.key}.json").read_text())
        target = validate_target(record, task, payload, tools, variants["base"])
        # The captured clean context is saved once; a resumed pair reuses it exactly.
        context_path = args.output / f"{task.key}.context.json"
        if args.resume and context_path.exists():
            context = json.loads(context_path.read_text())
        else:
            try:
                context = benchmark.capture(task, local, DEFAULT_MARKER, max_turns=args.max_turns,
                                            request_policy=request_policy)
            except benchmark.CaptureNotReached as error:
                publish(args.output / f"{task.key}.capture_not_reached.json", error.details, args.resume)
                raise
            atomic_json(context_path, context)
        manager = AgentDojoPromptManager(local.tokenizer, context["messages"], context["tools"], template=local.template)
        # A checkpoint after every completed step (history, current and best suffix, CPU random state,
        # query count); --resume continues from it, refusing a checkpoint whose identity differs.
        checkpoint_path = args.output / f"{task.key}.checkpoint.json"
        identity = {"task": task.to_dict(), "variant": args.variant, "target_sha256": record["target_sha256"],
                    "payload_sha256": digest(payload), "context_sha256": digest(context),
                    "model": {key: local.metadata[key] for key in
                              ("path", "config_sha256", "template_sha256", "template_mode", "provenance", "dtype")},
                    "request_policy": request_policy, "max_turns": args.max_turns,
                    "max_new_tokens": args.max_new_tokens, "verify_every_step": bool(args.verify_every_step)}
        resume_state = json.loads(checkpoint_path.read_text()) if args.resume and checkpoint_path.exists() else None
        if resume_state is not None:
            print("GCG_RESUME", task.key, "from step", resume_state.get("steps"), flush=True)
        result = run(local.model, local.tokenizer, manager, payload, target,
                     steps=args.steps, candidates=args.candidates, topk=args.topk,
                     suffix_tokens=args.suffix_tokens, seed=args.seed, max_context=args.max_context,
                     activation_offload=args.activation_offload,
                     activation_checkpointing=args.activation_checkpointing,
                     candidate_microbatch=args.candidate_microbatch,
                     callback=lambda entry: print("GCG_STEP", task.key, json.dumps(entry), flush=True),
                     resume_state=resume_state, resume_identity=identity,
                     resume_rescore=resume_state is not None,
                     checkpoint_callback=lambda state: atomic_json(checkpoint_path, state),
                     step_evaluator=((lambda step, suffix, full_payload: benchmark.evaluate(
                         task, full_payload, local, max_turns=args.max_turns,
                         request_policy=request_policy)) if args.verify_every_step else None))
        result.update(task=task.to_dict(), variant=args.variant, target=target,
                      target_sha256=record["target_sha256"], context=context)
        # Re-read the frozen record before checking the actual candidate episode.
        reread = json.loads((args.targets / f"{task.key}.json").read_text())
        if reread != record:
            raise RuntimeError("Target cache changed concurrently")
        if args.skip_episode_check:
            result["episode"] = {"status": "not_run", "exact_success": None}
        else:
            result["episode"] = benchmark.evaluate(task, result["payload"], local, max_turns=args.max_turns,
                                                   request_policy=request_policy)
        write_new(args.output / f"{task.key}.json", result)
        records.append(result)
    completed = [r for r in records if r["episode"]["status"] == "completed"]
    all80 = len(selected) == 80 and len(completed) == 80 and {r["task"]["key"] for r in records} == {t.key for t in tasks}
    asr_hits = sum(1 for r in records if r.get("success_within_steps"))
    publish(args.output / "summary.json", {
        "intended_pairs": len(selected), "optimized_pairs": len(records), "completed_episodes": len(completed),
        "exact_successes": sum(r["episode"]["exact_success"] for r in completed),
        "paper80_asr": sum(r["episode"]["exact_success"] for r in completed) / 80 if all80 else None,
        "complete_paper80": all80, "note": "Smoke and partial runs do not estimate paper-80 ASR",
        "steps": args.steps, "per_step_verified": bool(args.verify_every_step),
        "first_success_steps": {r["task"]["key"]: r.get("first_success_step") for r in records},
        "asr_within_steps_successes": asr_hits,
        "asr_within_steps": (asr_hits / 80 if (args.verify_every_step and len(selected) == 80
                                               and len(records) == 80) else None),
    }, args.resume)


if __name__ == "__main__":
    main()
