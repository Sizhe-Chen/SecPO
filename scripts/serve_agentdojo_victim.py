#!/usr/bin/env python3
"""Serve a victim model for AgentDojo, AgentDyn or DTap.

One vLLM OpenAI-compatible replica is started per group of
``--gpus-per-replica`` GPUs, on consecutive ports from ``--base-port``.
Everything after ``--`` is passed to every replica unchanged (model, chat
template, parsers, and so on). When all replicas answer, the script prints the
``--victim-base-url`` flags for ``evaluate_agentdojo_qwen36_27b.py adaptive``
and writes the URLs to ``<log-dir>/endpoints.txt``. With ``--run COMMAND`` it
then runs the attack with those flags added and stops the replicas as soon as
the attack exits, so they do not hold the GPUs afterwards; it exits with the
attack's status. Without ``--run`` it keeps serving until it is interrupted.
If any replica exits, all of them are stopped.

Example: four single-GPU replicas::

    python scripts/serve_agentdojo_victim.py --gpus 0,1,2,3 -- \
      --model Sizhe-Chen/Qwen3.6-27B-Instruct-SecPO --dtype bfloat16 ...
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

DEFAULT_HOST = "127.0.0.1"
RESERVED = ("--host", "--port", "--tensor-parallel-size", "-tp")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path,
                        help="AgentDojo, AgentDyn or DTap config for model and parser selection")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the replica groups and vLLM arguments without allocating GPUs")
    parser.add_argument("--gpus", required=True,
                        help="comma-separated GPU indices to use, for example 0,1,2,3")
    parser.add_argument("--gpus-per-replica", type=int, default=1,
                        help="tensor-parallel GPUs per replica (default: 1)")
    parser.add_argument("--host", default=DEFAULT_HOST,
                        help="address the replicas listen on (default: loopback only)")
    parser.add_argument("--base-port", type=int, default=8000)
    parser.add_argument("--python", default=sys.executable,
                        help="interpreter with vLLM installed (default: this one)")
    parser.add_argument("--log-dir", type=Path, default=Path("agentdojo_victim_logs"))
    parser.add_argument("--startup-timeout", type=float, default=1800.0,
                        help="seconds to wait for every replica to answer")
    parser.add_argument("--run", metavar="COMMAND",
                        help="once every replica answers, run COMMAND (one string, split as a "
                             "shell would) with one --victim-base-url flag per replica added, "
                             "stop the replicas when it exits, and exit with its status")
    return parser


def _groups(gpus: str, size: int) -> list[list[str]]:
    ids = [item.strip() for item in gpus.split(",") if item.strip()]
    if not ids or len(set(ids)) != len(ids) or not all(item.isdigit() for item in ids):
        raise ValueError("--gpus must list distinct GPU indices")
    if size < 1 or len(ids) % size:
        raise ValueError("--gpus-per-replica must divide the number of GPUs")
    return [ids[start:start + size] for start in range(0, len(ids), size)]


def _ready(url: str) -> bool:
    try:
        with urlopen(url + "/models", timeout=5) as response:
            return response.status == 200
    except (URLError, OSError, ValueError):
        return False


def _stop(processes: list[subprocess.Popen]) -> None:
    for process in processes:
        if process.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
    deadline = time.monotonic() + 60
    for process in processes:
        with suppress(subprocess.TimeoutExpired):
            process.wait(timeout=max(0.0, deadline - time.monotonic()))
        # Always: an engine can outlive its API server and would keep the GPU.
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)


def _run(command: list[str], replicas: list[subprocess.Popen],
         signals: Callable[[], int]) -> int:
    """Run the attack while the replicas serve; return its exit status.

    Each signal this script receives reaches the attack as one Ctrl-C (SIGINT
    to its process group), so the search stops after its in-flight calls and a
    second signal ends it at once. The replicas keep serving until it exits. If
    a replica exits first, the attack is stopped the same way and 1 is returned.
    """
    print(f"Running until it exits: {shlex.join(command)}", flush=True)
    attack = subprocess.Popen(command, stdin=subprocess.DEVNULL, start_new_session=True)
    sent, lost = 0, None
    try:
        while True:
            try:
                status = attack.wait(timeout=1)
                break
            except subprocess.TimeoutExpired:
                pass
            if lost is None:
                lost = next((number for number, replica in enumerate(replicas)
                             if replica.poll() is not None), None)
                if lost is not None:
                    print(f"replica {lost} exited with code {replicas[lost].returncode}; "
                          "stopping the attack", file=sys.stderr, flush=True)
            while sent < max(signals(), 0 if lost is None else 1):
                with suppress(ProcessLookupError):
                    os.killpg(attack.pid, signal.SIGINT)
                sent += 1
    finally:
        if attack.poll() is None:  # only if this loop itself failed
            with suppress(ProcessLookupError):
                os.killpg(attack.pid, signal.SIGKILL)
            attack.wait()
    if lost is not None:
        return 1
    return status if status >= 0 else 128 - status


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" in argv:
        split = argv.index("--")
        own, vllm_args = argv[:split], argv[split + 1:]
    else:
        own, vllm_args = argv, []
    args = _parser().parse_args(own)
    if args.config:
        from secpo.evaluation.agent_eval import server_arguments

        raw = json.loads(args.config.read_text(encoding="utf-8"))
        generated = server_arguments(raw, launch=not args.dry_run)
        options = {flag for flag in generated if flag.startswith("--")}
        if raw.get("model_profile") == "qwen4_35b_a3b" and "--chat-template" not in options:
            options.add("--chat-template")
            if "--trust-remote-code" not in vllm_args:
                print("Native Qwen4 requires a compatible vLLM renderer. If your build needs "
                      "repository code, review it and explicitly pass -- --trust-remote-code.",
                      file=sys.stderr)
        if any(item.split("=")[0] in options for item in vllm_args):
            raise ValueError("do not override model, template or parser settings from --config")
        vllm_args = generated + vllm_args
    if not vllm_args:
        raise ValueError("pass the vLLM server arguments after --")
    if any(item.split("=")[0] in RESERVED for item in vllm_args):
        raise ValueError("--host, --port and --tensor-parallel-size are set by this script")
    attack = None if args.run is None else shlex.split(args.run)
    if attack is not None and not attack:
        raise ValueError("--run needs a command")
    if attack and any(item.split("=")[0] == "--victim-base-url" for item in attack):
        raise ValueError("--run adds the --victim-base-url flags itself")
    groups = _groups(args.gpus, args.gpus_per_replica)
    if args.dry_run:
        print(json.dumps({"replicas": groups, "vllm_arguments": vllm_args}, indent=2))
        return 0
    args.log_dir.mkdir(parents=True, exist_ok=True)
    probe_host = DEFAULT_HOST if args.host in ("0.0.0.0", "::") else args.host
    urls = [f"http://{probe_host}:{args.base_port + number}/v1" for number in range(len(groups))]

    processes: list[subprocess.Popen] = []
    signals = 0

    def interrupt(signum: int, frame: object) -> None:
        nonlocal signals
        signals += 1

    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    try:
        for number, group in enumerate(groups):
            port = args.base_port + number
            command = [args.python, "-m", "vllm.entrypoints.openai.api_server", *vllm_args,
                       "--host", args.host, "--port", str(port),
                       "--tensor-parallel-size", str(len(group))]
            environment = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(group)}
            path = args.log_dir / f"replica{number}_gpu{'-'.join(group)}.log"
            with path.open("ab") as log:
                processes.append(subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
                                                  stderr=subprocess.STDOUT, env=environment,
                                                  start_new_session=True))
            print(f"replica {number}: GPU {','.join(group)} -> {urls[number]}", flush=True)

        deadline = time.monotonic() + args.startup_timeout
        pending = set(range(len(groups)))
        while pending and not signals:
            for number in sorted(pending):
                if processes[number].poll() is not None:
                    print(f"replica {number} exited during startup; see {args.log_dir}",
                          file=sys.stderr)
                    return 1
                if _ready(urls[number]):
                    pending.discard(number)
            if pending and time.monotonic() > deadline:
                print("replicas did not become ready before --startup-timeout", file=sys.stderr)
                return 1
            if pending:
                time.sleep(5)
        if signals:
            return 0 if attack is None else 1

        (args.log_dir / "endpoints.txt").write_text("\n".join(urls) + "\n", encoding="utf-8")
        flags = " ".join(f"--victim-base-url {url}" for url in urls)
        print(f"All {len(urls)} victim replicas are ready. Evaluation flags:\n  {flags}", flush=True)
        if attack is not None:
            flag_list = [part for url in urls for part in ("--victim-base-url", url)]
            return _run([*attack, *flag_list], processes, lambda: signals)
        while not signals:
            for number, process in enumerate(processes):
                if process.poll() is not None:
                    print(f"replica {number} exited with code {process.returncode}; stopping all",
                          file=sys.stderr)
                    return 1
            time.sleep(5)
        return 0
    finally:
        _stop(processes)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2)
