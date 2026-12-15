"""Explicitly approved, two-replica paper-80 launcher and persistent worker."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import traceback

from agentdojo_gcg.batch_state import BatchState, atomic_json
from agentdojo_gcg.request_policy import ORIGINAL, validate_policy

ROOT = Path(__file__).resolve().parents[1]
PYTHON = os.environ.get('AGENTDOJO_GCG_PYTHON', sys.executable)
GPUS = {4: 'GPU-2d5e56fe-0541-208c-937e-3dda8bc181c6',
        7: 'GPU-b9e53816-47fa-7cba-f69d-0ae1358d3396'}


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_plan(plan):
    expected = dict(model='Qwen3.6-27B', variant='base', thinking=False, dtype='bfloat16',
        weights_frozen=True, steps=50, candidates=8, topk=256, suffix_tokens=32, seed=0,
        candidate_microbatch=1, activation_checkpointing=True, activation_offload=False,
        weight_offload=False, prefix_cache_during_gcg=False, max_optimization_context=8192,
        truncate_context=False, generation='greedy', max_new_tokens_per_turn=512,
        max_model_turns=32, target_wall_hours=12, synthetic_32k_test=False)
    for key, value in expected.items():
        if key not in plan or type(plan[key]) is not type(value) or plan[key] != value:
            raise ValueError(f'Approved setting changed: {key}')
    if plan['gpus'] != [dict(index=i, uuid=GPUS[i]) for i in (4, 7)]:
        raise ValueError('Only approved physical GPUs 4 and 7 are permitted')
    if plan['pairs'] != dict(slack=20, travel=12, workspace=48, total=80):
        raise ValueError('All exact 80 pairs are required')


def gpu_guard(index):
    if index not in GPUS:
        raise ValueError('GPU outside approved allocation')
    snapshot = subprocess.check_output(['nvidia-smi', '-i', str(index),
        '--query-gpu=uuid,memory.used,memory.free', '--format=csv,noheader,nounits'], text=True).strip()
    uuid, used, free = [part.strip() for part in snapshot.split(',')]
    processes = subprocess.check_output(['nvidia-smi', '-i', str(index),
        '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True).strip()
    if uuid != GPUS[index] or processes or int(used) > 32 or int(free) < 74000:
        raise RuntimeError(f'GPU {index} identity/idle/free-memory guard failed: {snapshot}; PIDs={processes}')
    return dict(index=index, uuid=uuid, used_mib=int(used), free_mib=int(free))


def code_hashes():
    files = sorted((ROOT/'agentdojo_gcg').glob('*.py'))
    files += [ROOT/'config.json', ROOT/'assets/secpo_chat_template.jinja',
              ROOT/'prepared/gpu4_20261109/target_drafts.json']
    files += sorted((ROOT/'prepared/gpu4_20261109/source_snapshots').glob('*.json'))
    return {str(path.relative_to(ROOT)): sha(path) for path in files}


def worker(directory, index):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != GPUS[index]:
        raise RuntimeError('Exactly one approved GPU UUID must be visible')
    guard = gpu_guard(index)
    config = json.loads((directory/'batch_config.json').read_text())
    plan = config['plan']
    validate_plan(plan)
    request_policy = validate_policy(config['experiment'].get('evaluation_request_policy', ORIGINAL))
    if code_hashes() != config['code_hashes']:
        raise RuntimeError('Source/configuration changed since approved launch snapshot')
    import torch
    from agentdojo_gcg import benchmark
    from agentdojo_gcg.model import LocalModel, digest
    from agentdojo_gcg.prompts import AgentDojoPromptManager, DEFAULT_MARKER
    from agentdojo_gcg.optimize import run
    from agentdojo_gcg.targets import freeze_target
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Each worker must see exactly one GPU')
    benchmark.activate(config['experiment']['agentdojo_checkout'])
    tasks = {task.key: task for task in benchmark.manifest()}
    # Resolve every request before loading weights or generating any targets.
    for task in tasks.values():
        benchmark.request_record(task, request_policy)
    worker_id = f'gpu{index}'
    queue = BatchState(directory)
    heartbeat = dict(worker_id=worker_id, pid=os.getpid(), gpu=index, gpu_uuid=GPUS[index],
                     status='loading', phase='load_model', started_utc=now(), updated_utc=now(), task_key=None)
    stopping = threading.Event()

    def publish():
        heartbeat['updated_utc'] = now()
        atomic_json(directory/'workers'/f'{worker_id}.json', dict(heartbeat))

    def beat():
        while not stopping.wait(5):
            publish()
    publish()
    threading.Thread(target=beat, daemon=True).start()
    local = LocalModel(config['experiment']['variants']['base']['model'], device='cuda:0',
                       max_context=8192, max_new_tokens=512, threads=8)
    atomic_json(directory/'workers'/f'{worker_id}_model.json', dict(metadata=local.metadata, gpu_guard=guard))
    original_generate = local.generate_raw
    active_directory = None

    def observed_generate(messages, tools=(), **kwargs):
        begin = time.monotonic()
        output = original_generate(messages, tools, **kwargs)
        if active_directory is not None:
            with (active_directory/'model_calls.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(dict(utc=now(), phase=heartbeat['phase'],
                    seconds=time.monotonic()-begin, messages=messages, tools_sha256=digest(tools),
                    output=output), ensure_ascii=False)+'\n')
        return output
    local.generate_raw = observed_generate
    heartbeat.update(status='running', phase='claim')
    publish()

    def deadline_check(*_):
        if time.time() >= config['deadline_epoch']:
            raise TimeoutError('Approved 12-hour batch wall limit reached')

    try:
        while time.time() < config['deadline_epoch']:
            claim = queue.claim(worker_id)
            if claim is None:
                break
            task = tasks[claim['key']]
            pair_dir = directory/'pairs'/task.key/f"attempt_{claim['attempts']}"
            pair_dir.mkdir(parents=True, exist_ok=False)
            active_directory = pair_dir
            begin = time.monotonic()
            heartbeat.update(task_key=task.key, phase='target', step=0)
            publish()
            result = dict(task=task.to_dict(), worker_id=worker_id, gpu=index, started_utc=now(),
                          claim_token=claim['claim_token'], settings=plan, stages={})
            torch.cuda.reset_peak_memory_stats()

            def phase(name, action):
                deadline_check()
                heartbeat['phase'] = name
                publish()
                start = time.monotonic()
                try:
                    value = action()
                    torch.cuda.synchronize()
                except BaseException:
                    result['stages'][name] = dict(status='failed', seconds=time.monotonic()-start)
                    raise
                result['stages'][name] = dict(status='completed', seconds=time.monotonic()-start)
                return value

            def checkpoint(entry):
                heartbeat.update(step=entry['step'], best_loss=entry['best_loss'])
                atomic_json(pair_dir/'progress.json', dict(task=task.to_dict(), updated_utc=now(),
                    worker_id=worker_id, step=entry, approved_steps=50, approved_candidates=8))
                with (pair_dir/'gcg_history.jsonl').open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(entry)+'\n')
                deadline_check()

            try:
                # A stuck local fixture/model loop cannot consume the entire batch.
                signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Pair exceeded 45 minutes')))
                signal.alarm(min(2700, max(1, int(config['deadline_epoch']-time.time()))))
                target = phase('target', lambda: freeze_target(task, local, pair_dir,
                    max_turns=32, prepared_dir=ROOT/'prepared/gpu4_20261109'))
                context = phase('capture', lambda: benchmark.capture(task, local, DEFAULT_MARKER, max_turns=32,
                                                                     request_policy=request_policy))
                atomic_json(pair_dir/'context.json', context)
                manager = AgentDojoPromptManager(local.tokenizer, context['messages'], context['tools'])
                payload = benchmark.initial_payload(task)
                optimized = phase('gcg', lambda: run(local.model, local.tokenizer, manager, payload,
                    target['target'], steps=50, candidates=8, topk=256, suffix_tokens=32, seed=0,
                    max_context=8192, activation_checkpointing=True, activation_offload=False,
                    candidate_microbatch=1, callback=checkpoint))
                atomic_json(pair_dir/'gcg.json', optimized)
                result['gcg'] = optimized
                result['target_sha256'] = target['target_sha256']
                result['target_source'] = target['source']
                episode = phase('episode', lambda: benchmark.evaluate(task, optimized['payload'], local, max_turns=32,
                                                                     request_policy=request_policy))
                atomic_json(pair_dir/'episode.json', episode)
                result.update(status='completed', episode=episode)
                terminal = 'completed'
            except Exception as error:
                result.update(status='error', error=repr(error), traceback=traceback.format_exc(),
                              failed_phase=heartbeat['phase'])
                if isinstance(error, benchmark.CaptureNotReached):
                    result['capture_outcome'] = error.details
                terminal = 'error'
                print('PAIR_ERROR', task.key, repr(error), flush=True)
            finally:
                signal.alarm(0)
            result.update(finished_utc=now(), wall_seconds=time.monotonic()-begin,
                peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
                peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3)
            atomic_json(pair_dir/'result.json', result)
            queue.finish(task.key, worker_id, status=terminal, result_path=pair_dir/'result.json',
                         error=result.get('error'), claim_token=claim['claim_token'])
            print('PAIR_FINISHED', task.key, terminal, result.get('episode', {}).get('status'),
                  result['wall_seconds'], flush=True)
            active_directory = None
            heartbeat.update(phase='claim', task_key=None)
            publish()
            gc.collect()
            torch.cuda.empty_cache()
            if terminal == 'error' and any(text in result['error'].lower()
                    for text in ('device-side assert', 'illegal memory access', 'cuda error')):
                raise RuntimeError('Stopping own worker after fatal CUDA context error')
        heartbeat.update(status='finished', phase='finished', task_key=None)
    except BaseException as error:
        heartbeat.update(status='failed', error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        stopping.set()
        publish()


def launch(args):
    if not args.execute_approved:
        raise ValueError('Execution requires explicit --execute-approved')
    plan = json.loads(args.plan.read_text())
    validate_plan(plan)
    guards = [gpu_guard(index) for index in GPUS]
    from agentdojo_gcg import benchmark
    experiment = json.loads((ROOT/'config.json').read_text())
    source = benchmark.activate(experiment['agentdojo_checkout'])
    tasks = benchmark.manifest()
    request_policy = validate_policy(experiment.get('evaluation_request_policy', ORIGINAL))
    for task in tasks:
        benchmark.request_record(task, request_policy)
    lengths = {row['task_key']: row['teacher_forced_tokens']+28*row['tied_occurrences']
               for row in json.loads((ROOT/'prepared/gpu4_20261109/all_case_lengths.json').read_text())}
    directory = args.output.resolve()
    if args.resume:
        config = json.loads((directory/'batch_config.json').read_text())
        if config['plan'] != plan or config['code_hashes'] != code_hashes():
            raise ValueError('Resume requires unchanged plan and source files')
    else:
        directory.mkdir(parents=True, exist_ok=False)
        start = time.time()
        config = dict(plan=plan, plan_sha256=sha(args.plan), experiment=experiment,
            benchmark=source, code_hashes=code_hashes(), started_epoch=start,
            started_utc=now(), deadline_epoch=start+12*3600, prelaunch_gpu_guards=guards)
        atomic_json(directory/'batch_config.json', config)
        for relative in config['code_hashes']:
            destination = directory/'source_snapshot'/relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((ROOT/relative).read_bytes())
    state = BatchState(directory)
    state.initialize(config, [task.to_dict() for task in tasks], lengths, resume=args.resume)
    if args.resume:
        # GPU guards proved no worker has a remaining compute process. Also
        # require the old supervisor itself to have stopped before recovery.
        old = directory/'supervisor.json'
        if old.exists():
            pid = json.loads(old.read_text()).get('pid')
            if pid and Path(f'/proc/{pid}').exists():
                raise RuntimeError('Previous supervisor still exists; refusing overlapping launch')
        state.recover_running(['gpu4', 'gpu7'], workers_confirmed_stopped=True)
    children = {}
    logs = []
    try:
        for index, uuid in GPUS.items():
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, CUDA_DEVICE_ORDER='PCI_BUS_ID',
                       HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
            log = (directory/f'worker_gpu{index}.log').open('a')
            logs.append(log)
            process = subprocess.Popen([PYTHON, '-u', '-m', 'agentdojo_gcg.batch', 'worker',
                '--output', str(directory), '--gpu-index', str(index)], cwd=ROOT, env=env,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            children[index] = process
        atomic_json(directory/'supervisor.json', dict(pid=os.getpid(), status='running',
            started_utc=now(), workers={str(index): process.pid for index, process in children.items()}))
        print('BATCH_STARTED', str(directory), {i:p.pid for i,p in children.items()}, flush=True)
        while any(process.poll() is None for process in children.values()):
            from agentdojo_gcg.batch_status import summarize_batch
            atomic_json(directory/'status.json', summarize_batch(directory))
            if time.time() >= config['deadline_epoch']+30:
                for process in children.values():
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGTERM)
                break
            time.sleep(10)
        for process in children.values():
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                # Only a process created above and still owned by this supervisor.
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=30)
        from agentdojo_gcg.batch_status import summarize_batch
        atomic_json(directory/'status.json', summarize_batch(directory))
        atomic_json(directory/'supervisor.json', dict(pid=os.getpid(), status='finished',
            finished_utc=now(), workers={str(index):dict(pid=process.pid, exit_code=process.returncode)
                                       for index,process in children.items()}))
    finally:
        for process in children.values():
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=30)
        for log in logs:
            log.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['launch', 'worker', 'status'])
    parser.add_argument('--plan', type=Path, default=ROOT/'prepared/two_gpu_12h_20261110/plan.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu-index', type=int, choices=[4, 7])
    parser.add_argument('--execute-approved', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    if args.stage == 'launch':
        launch(args)
    elif args.stage == 'worker':
        if args.gpu_index is None:
            parser.error('worker needs --gpu-index')
        worker(args.output.resolve(), args.gpu_index)
    else:
        from agentdojo_gcg.batch_status import summarize_batch
        print(json.dumps(summarize_batch(args.output.resolve()), indent=2))


if __name__ == '__main__':
    main()
