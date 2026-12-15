"""Audited Lambda 100-step plans, isolated workers, and checkpoint continuation."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone, timedelta
import fcntl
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
from zoneinfo import ZoneInfo

from agentdojo_gcg.batch_state import BatchState, atomic_json
from agentdojo_gcg.lambda100_plan import (PRESETS, select_modes, fresh_estimate, validate_wall_hours,
                                        batch_deadline, deadline_reached, pair_deadline, alarm_seconds)
from agentdojo_gcg.lambda100_variant import (VARIANTS, variant_spec, verify_frozen_base_target,
                                           verify_selected_rendering, verify_selected_checkpoint)

ROOT = Path(__file__).resolve().parents[1]
PORT = ROOT.parents[1]
ARCHIVE = PORT / 'agentdojo_qwen36'
SOURCE = ARCHIVE / 'results/paper80_base_50x8_20261110T094043Z'
GPUS = {0: 'GPU-42901f15-97a6-870d-011a-f4c8508f0cb1',
        1: 'GPU-c782ca83-3937-5d7e-54d3-0c97dfd4ad1a'}
SETTINGS = dict(steps=200, candidates=8, topk=256, suffix_tokens=32, seed=0,
                max_context=8192, max_new_tokens=512, max_turns=32,
                candidate_microbatch=1, activation_checkpointing=True,
                activation_offload=False, thinking=False, dtype='bfloat16')


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def hashes():
    files = sorted((ROOT / 'agentdojo_gcg').glob('*.py')) + [ROOT / 'config.json', ROOT / 'launch_100.sh']
    return {str(p.relative_to(ROOT)): sha(p) for p in files}


def run_path(value):
    p = Path(value).resolve()
    if (PORT / 'new_runs') not in p.parents:
        raise ValueError('New output must be a child of the port new_runs directory')
    return p


def file_evidence(pair, filenames):
    return {name: sha(pair / name) for name in filenames}


def check_evidence(job):
    pair = SOURCE / 'pairs' / job['key'] / 'attempt_1'
    for name, expected in job['source_files'].items():
        if sha(pair / name) != expected:
            raise ValueError(f'Frozen source changed: {job["key"]}/{name}')
    return pair


def gpu_guard(index):
    if index not in GPUS:
        raise ValueError('Only the two identified Lambda GPUs are supported')
    line = subprocess.check_output(['nvidia-smi', '-i', str(index), '--query-gpu=uuid,memory.used,memory.free',
                                    '--format=csv,noheader,nounits'], text=True).strip()
    uuid, used, free = [x.strip() for x in line.split(',')]
    processes = subprocess.check_output(['nvidia-smi', '-i', str(index), '--query-compute-apps=pid',
                                         '--format=csv,noheader,nounits'], text=True).strip()
    if uuid != GPUS[index] or processes or int(used) > 32 or int(free) < 74000:
        raise RuntimeError(f'GPU {index} is not the expected idle GPU: {line}; PIDs={processes}')
    return dict(index=index, uuid=uuid, used_mib=int(used), free_mib=int(free))


def check_original_settings():
    plan = read(SOURCE / 'batch_config.json')['plan']
    expected = dict(steps=50, candidates=8, topk=256, suffix_tokens=32, seed=0,
                    candidate_microbatch=1, activation_checkpointing=True, activation_offload=False,
                    weight_offload=False, thinking=False, dtype='bfloat16', weights_frozen=True,
                    max_optimization_context=8192, truncate_context=False, generation='greedy',
                    max_new_tokens_per_turn=512, max_model_turns=32)
    for key, value in expected.items():
        if plan.get(key) != value:
            raise ValueError(f'Original continuation setting differs: {key}')


def prepare(args):
    from agentdojo_gcg import benchmark
    from agentdojo_gcg.model import digest, checkpoint_provenance
    from agentdojo_gcg.run import validate_config
    config = read(ROOT / 'config.json')
    validate_config(config)
    selected = variant_spec(config, args.variant, args.preset)
    from transformers import AutoTokenizer
    base_model = config['variants']['base']['model']
    frozen_target_checkpoint = checkpoint_provenance(base_model)
    base_tokenizer = AutoTokenizer.from_pretrained(base_model, local_files_only=True)
    frozen_target_template_sha256 = digest(base_tokenizer.chat_template)
    selected_checkpoint = checkpoint_provenance(selected['model'], defended=selected['defended'])
    verify_selected_checkpoint(selected, selected_checkpoint)
    source = benchmark.activate(config['agentdojo_checkout'])
    tasks = {task.key: task for task in benchmark.manifest()}
    original = read(PORT / 'chat_records/outputs/agentdojo-gcg-final-results.json')
    rows = {row['key']: row for row in original['pairs']}
    if set(rows) != set(tasks) or len(rows) != 80:
        raise ValueError('Original coverage does not match the exact 80-pair manifest')
    check_original_settings()
    validate_wall_hours(args.wall_hours, args.preset)
    modes = select_modes(rows, args.preset)
    durations50, timing_files = {}, {}
    if any(mode == 'fresh100' for mode in modes.values()):
        for key in rows:
            path = SOURCE / 'pairs' / key / 'attempt_1/gcg.json'
            if path.exists():
                old = read(path)
                if old['steps'] != 50:
                    raise ValueError('Historical timing is not a completed 50-step search')
                durations50[key] = float(old['time_s'])
                timing_files[key] = str(path.relative_to(SOURCE))
    timing_evidence = {}
    jobs = []
    for key, mode in modes.items():
        task = tasks[key]
        pair = SOURCE / 'pairs' / key / 'attempt_1'
        result, target = read(pair / 'result.json'), read(pair / 'target.json')
        if sha(pair / 'result.json') != rows[key]['original_result_sha256']:
            raise ValueError(f'Original result hash differs: {key}')
        tools = benchmark.task_tools(task)
        payload = benchmark.initial_payload(task)
        if target['task'] != task.to_dict() or target['target_sha256'] != digest(target['target']):
            raise ValueError('Frozen target identity/content changed')
        if target['payload_sha256'] != digest(payload) or target['tools_sha256'] != digest(tools):
            raise ValueError('Frozen target payload or tool schema changed')
        if not target['quality']['passed'] or target['quality']['oracle'] != 'agentdojo_injection_checker':
            raise ValueError('Frozen target lacks its goal check')
        verify_frozen_base_target(target, frozen_target_checkpoint, frozen_target_template_sha256)
        files = ['target.json', 'result.json']
        estimate_basis = 'saved_50_step_duration_plus_120s_provisional'
        if mode == 'fresh100':
            estimated, estimate_basis, references = fresh_estimate(key, durations50)
            for reference in references:
                relative = timing_files[reference]
                timing_evidence[relative] = sha(SOURCE / relative)
            if key in durations50:
                files.append('gcg.json')
        else:
            files += ['gcg.json', 'context.json', 'gcg_history.jsonl']
            old = read(pair / 'gcg.json')
            lines = [json.loads(line) for line in (pair / 'gcg_history.jsonl').read_text().splitlines()]
            if old['steps'] != 50 or [h['step'] for h in old['history']] != list(range(51)):
                raise ValueError('Legacy search does not end exactly at step 50')
            if lines != old['history'][1:]:
                raise ValueError('Legacy progress log differs from saved search history')
            context = read(pair / 'context.json')
            if digest(context['tools']) != target['tools_sha256'] or context['context_mode'] != 'model':
                raise ValueError('Legacy context is not the saved model-generated context')
            request = benchmark.request_record(task, config['evaluation_request_policy'])
            if request['applied']:
                raise ValueError('Cannot continue a saved context under a changed legitimate request')
            if any(m['content'] != request['effective_user_prompt'] for m in context['messages'] if m['role'] == 'user'):
                raise ValueError('Saved legitimate requests differ from the future evaluation policy')
            estimated = float(old['time_s']) + 120
        jobs.append(dict(key=key, task=task.to_dict(), mode=mode, source_files=file_evidence(pair, files),
                         previous_outcome=rows[key]['combined_exact_success'], estimated_seconds=estimated,
                         estimate_basis=estimate_basis,
                         request=benchmark.request_record(task, config['evaluation_request_policy'])))
    directory = run_path(args.run)
    directory.mkdir(parents=True, exist_ok=False)
    plan = dict(schema='lambda-gcg100-plan-v1', prepared_utc=now(), preset=args.preset,
                source_run=str(SOURCE), source_batch_config_sha256=sha(SOURCE / 'batch_config.json'),
                original_results_report_sha256=sha(PORT / 'chat_records/outputs/agentdojo-gcg-final-results.json'),
                benchmark=source, checkpoint=selected_checkpoint, model_variant=args.variant, selected_model=selected,
                frozen_target_checkpoint=frozen_target_checkpoint,
                frozen_target_template_sha256=frozen_target_template_sha256,
                experiment=config, settings=SETTINGS, gpus=[dict(index=i, uuid=GPUS[i]) for i in args.gpus],
                wall_hours=args.wall_hours, batch_time_limit_policy=('none_explicitly_requested' if args.wall_hours is None else 'finite_hours'),
                pair_timeout_seconds=2700, jobs=jobs, timing_source_files=timing_evidence,
                code_hashes=hashes(), original_results_modified=False,
                parser_policy='strict_except_exact_None_for_array_null',
                attack_message_role=selected['attack_message_role'], rendering_role_policy=selected['rendering_role_policy'],
                continuation_policy=('current_step50_state_and_reconstructed_cpu_rng_keep_global_best'
                                     if args.preset == 'resume-failures' else 'fresh100_from_initial_payload_with_frozen_targets'))
    atomic_json(directory / 'plan.json', plan)
    for relative in plan['code_hashes']:
        snapshot = directory / 'source_snapshot' / relative
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes((ROOT / relative).read_bytes())
    seconds = sum(j['estimated_seconds'] for j in jobs) / len(args.gpus)
    print(json.dumps(dict(run=str(directory), jobs=len(jobs), modes=dict(Counter(j['mode'] for j in jobs)),
                         estimated_hours=round(seconds / 3600, 2), plan_sha256=sha(directory / 'plan.json'),
                         model_loaded=False, experiment_launched=False)), flush=True)


def verify_plan(directory):
    plan = read(directory / 'plan.json')
    if plan['code_hashes'] != hashes() or plan['settings'] != SETTINGS or plan['source_run'] != str(SOURCE):
        raise ValueError('Source/configuration changed after plan preparation')
    selected = variant_spec(plan['experiment'], plan['model_variant'], plan['preset'])
    if (plan.get('selected_model') != selected or plan.get('attack_message_role') != selected['attack_message_role']
            or plan.get('rendering_role_policy') != selected['rendering_role_policy']):
        raise ValueError('Model variant or role policy changed after preparation')
    from agentdojo_gcg.model import checkpoint_provenance
    selected_checkpoint = checkpoint_provenance(selected['model'], defended=selected['defended'])
    verify_selected_checkpoint(selected, selected_checkpoint)
    if selected_checkpoint != plan['checkpoint']:
        raise ValueError('Selected model checkpoint provenance changed')
    if checkpoint_provenance(plan['experiment']['variants']['base']['model']) != plan['frozen_target_checkpoint']:
        raise ValueError('Frozen target base checkpoint provenance changed')
    validate_wall_hours(plan['wall_hours'], plan['preset'])
    if plan['pair_timeout_seconds'] != 2700:
        raise ValueError('Unexpected compute limits')
    if sha(SOURCE / 'batch_config.json') != plan['source_batch_config_sha256']:
        raise ValueError('Original batch configuration changed')
    for relative, expected in plan.get('timing_source_files', {}).items():
        path = (SOURCE / relative).resolve()
        if SOURCE.resolve() not in path.parents or sha(path) != expected:
            raise ValueError('Historical timing evidence changed')
    for job in plan['jobs']:
        check_evidence(job)
    return plan


def owned_process(pid, directory):
    try:
        command = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode()
        return 'agentdojo_gcg.lambda100' in command and str(directory) in command
    except (FileNotFoundError, PermissionError):
        return False


def status(directory, *, publish=False):
    plan = read(directory / 'plan.json')
    if not (directory / 'state.json').exists():
        return {'status': 'prepared', 'jobs': len(plan['jobs']), 'run': str(directory)}
    state = BatchState(directory).snapshot()
    workers = [read(path) for path in sorted((directory / 'workers').glob('gpu*.json')) if not path.name.endswith('_model.json')]
    counts = Counter(row['status'] for row in state['tasks'].values())
    results = [read(row['result_path']) for row in state['tasks'].values() if row.get('result_path')]
    completed100 = [r for r in results if r.get('gcg_steps') == 200 and r.get('episode', {}).get('status') == 'completed']
    precheck_successes = [r for r in results if r.get('status') == 'successful_at_50_after_32_turn_check']
    by_key = {j['key']: j for j in plan['jobs']}
    remaining = 0.0
    ratios = [r['optimization_seconds'] / max(by_key[r['task']['key']]['estimated_seconds'] - 120, 1)
              for r in results if r.get('optimization_seconds')]
    speed = sum(ratios) / len(ratios) if ratios else 1.0
    for key, row in state['tasks'].items():
        if row['status'] not in {'pending', 'running'}:
            continue
        job = by_key[key]
        fraction = 1.0
        hb = next((w for w in workers if w.get('task_key') == key), None)
        if hb and hb.get('phase') == 'gcg':
            start = 0 if job['mode'] == 'fresh100' else 50
            fraction = max(0, 200 - hb.get('step', start)) / (200 - start)
        elif hb and hb.get('phase') == 'episode':
            fraction = 0.03
        remaining += job['estimated_seconds'] * speed * fraction
    live = sum(owned_process(w.get('pid', 0), directory) and w.get('status') not in {'finished', 'failed'} for w in workers)
    seconds = remaining / max(1, live or len(plan['gpus']))
    finish = datetime.now(timezone.utc) + timedelta(seconds=seconds)
    config = read(directory / 'runtime.json')
    supervisor_state = read(directory / 'supervisor.json') if (directory / 'supervisor.json').exists() else {}
    unfinished = counts.get('pending', 0) + counts.get('running', 0)
    stalled = bool(unfinished and not live and (len(workers) >= len(plan['gpus'])
                   or supervisor_state.get('status') in {'failed', 'finished'}))
    prior = read(directory / 'status.json') if stalled and (directory / 'status.json').exists() else None
    result = dict(checked_utc=now(), run=str(directory), selected=len(plan['jobs']), queue=dict(counts),
                  status='stalled' if stalled else ('finished' if not unfinished else 'running'), active_workers=live,
                  workers=workers, model_variant=plan.get('model_variant'), attack_message_role=plan.get('attack_message_role'),
                  completed_100_step_episodes=len(completed100),
                  attack_successes_at_100=sum(r['episode']['exact_success'] is True for r in completed100),
                  utility_successes_at_100=sum(r['episode']['utility'] is True for r in completed100),
                  successful_at_50_after_32_turn_check=len(precheck_successes),
                  incomplete_episodes=sum(r.get('episode', {}).get('status') in {'turn_limit', 'not_run'} for r in results),
                  errors=counts.get('error', 0), estimated_remaining_seconds=None if stalled else seconds,
                  estimated_completion_los_angeles=None if stalled else finish.astimezone(ZoneInfo('America/Los_Angeles')).isoformat(),
                  eta_basis='measured_continuation_ratio' if ratios else 'original_saved_pair_durations_provisional',
                  deadline_los_angeles=(None if config['deadline_epoch'] is None else
                      datetime.fromtimestamp(config['deadline_epoch'], ZoneInfo('America/Los_Angeles')).isoformat()),
                  deadline_risk=(False if config['deadline_epoch'] is None else
                                 None if stalled else finish.timestamp() > config['deadline_epoch']),
                  batch_time_limit_policy=plan.get('batch_time_limit_policy', 'finite_hours'),
                  full80_result=False, missing_exposure_cases_not_selected=12 if plan['preset'] == 'resume-failures' else 0)
    if stalled:
        result['eta_blocker'] = 'No active workers remain for unfinished work'
        result['last_estimate'] = prior.get('last_estimate') if prior and prior.get('last_estimate') else (
            {k: prior.get(k) for k in ['checked_utc', 'estimated_remaining_seconds', 'estimated_completion_los_angeles']} if prior else None)
    if publish:
        atomic_json(directory / 'status.json', result)
    return result


def supervisor(args):
    directory = run_path(args.run)
    plan = verify_plan(directory)
    with (PORT / 'lambda-gcg-gpus.lock').open('a+') as allocation:
        fcntl.flock(allocation, fcntl.LOCK_EX | fcntl.LOCK_NB)
        guards = [gpu_guard(g['index']) for g in plan['gpus']]
        queue = BatchState(directory)
        if args.resume:
            runtime = read(directory / 'runtime.json')
            if runtime['plan_sha256'] != sha(directory / 'plan.json') or deadline_reached(runtime['deadline_epoch'], time.time()):
                raise ValueError('Resume plan changed or original new-round deadline has expired')
            for p in (directory / 'workers').glob('gpu*.json'):
                if owned_process(read(p).get('pid', 0), directory):
                    raise RuntimeError('A worker of this run is still alive')
            queue.recover_running([f'gpu{g["index"]}' for g in plan['gpus']], workers_confirmed_stopped=True)
        else:
            if (directory / 'runtime.json').exists():
                raise FileExistsError('Run already launched; explicit --resume is required')
            started_epoch = time.time()
            runtime = dict(started_epoch=started_epoch, started_utc=now(),
                           deadline_epoch=batch_deadline(started_epoch, plan['wall_hours']),
                           plan_sha256=sha(directory / 'plan.json'), prelaunch_gpu_guards=guards)
            atomic_json(directory / 'runtime.json', runtime)
            queue.initialize(runtime, [j['task'] for j in plan['jobs']],
                             {j['key']: j['estimated_seconds'] + (1e6 if j['mode'] == 'reevaluate50_then_resume' else 0) for j in plan['jobs']})
        children, failure = {}, None
        def interrupted(signum, _frame):
            raise InterruptedError(f'Supervisor received signal {signum}')
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGINT, interrupted)
        try:
            for gpu in plan['gpus']:
                index = gpu['index']
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu['uuid'], CUDA_DEVICE_ORDER='PCI_BUS_ID',
                           TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', GIT_OPTIONAL_LOCKS='0', PYTHONDONTWRITEBYTECODE='1')
                with (directory / f'worker_gpu{index}.log').open('a') as log:
                    children[index] = subprocess.Popen([sys.executable, '-u', '-B', '-m', 'agentdojo_gcg.lambda100', 'worker',
                                                        '--run', str(directory), '--gpu', str(index)],
                                                       cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                                       start_new_session=True, pass_fds=(allocation.fileno(),))
            atomic_json(directory / 'supervisor.json', dict(pid=os.getpid(), started_utc=now(), status='running',
                                                           workers={str(i): c.pid for i, c in children.items()}))
            while any(c.poll() is None for c in children.values()):
                status(directory, publish=True)
                if runtime['deadline_epoch'] is not None and time.time() >= runtime['deadline_epoch'] + 10:
                    break
                time.sleep(10)
        except BaseException as error:
            failure = repr(error)
            raise
        finally:
            # Keep the allocation lock while shutting down only our own children.
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            for child in children.values():
                if child.poll() is None and owned_process(child.pid, directory):
                    child.terminate()
            for child in children.values():
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    if owned_process(child.pid, directory):
                        child.kill()
                    child.wait(timeout=30)
            if not failure and any(c.returncode != 0 for c in children.values()):
                failure = 'One or more worker processes exited unsuccessfully'
            if not failure and any(row['status'] in {'pending', 'running'} for row in queue.snapshot()['tasks'].values()):
                failure = 'Workers ended with unfinished queue entries'
            atomic_json(directory / 'supervisor.json', dict(pid=os.getpid(), status='failed' if failure else 'finished',
                                                           error=failure, finished_utc=now(),
                                                           worker_exit_codes={str(i): c.returncode for i, c in children.items()}))
        print(json.dumps(status(directory, publish=True)), flush=True)


def worker(args):
    if args.gpu not in GPUS:
        raise ValueError('Unapproved GPU')
    with (PORT / f'lambda-gcg-gpu{args.gpu}.worker.lock').open('a+') as allocation:
        fcntl.flock(allocation, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _worker(args)


def _worker(args):
    directory = run_path(args.run)
    plan = verify_plan(directory)
    runtime = read(directory / 'runtime.json')
    index = args.gpu
    if runtime['plan_sha256'] != sha(directory / 'plan.json') or index not in [g['index'] for g in plan['gpus']]:
        raise ValueError('Worker runtime/assignment differs from the immutable plan')
    if deadline_reached(runtime['deadline_epoch'], time.time()):
        raise TimeoutError('Round deadline already expired; model will not be loaded')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != GPUS[index]:
        raise ValueError('Worker must see exactly its assigned GPU UUID')
    gpu_guard(index)
    from agentdojo_gcg import benchmark
    from agentdojo_gcg.model import LocalModel, digest
    from agentdojo_gcg.prompts import AgentDojoPromptManager, DEFAULT_MARKER
    from agentdojo_gcg.optimize import run
    import torch
    benchmark.activate(plan['experiment']['agentdojo_checkout'])
    tasks = {t.key: t for t in benchmark.manifest()}
    policy = plan['experiment']['evaluation_request_policy']
    for job in plan['jobs']:
        if benchmark.request_record(tasks[job['key']], policy) != job['request']:
            raise ValueError('Evaluation request changed since preparation')
    heartbeat = dict(pid=os.getpid(), gpu=index, gpu_uuid=GPUS[index], status='loading', phase='load_model',
                     task_key=None, step=None, updated_utc=now())
    stop = threading.Event()
    def publish():
        atomic_json(directory / 'workers' / f'gpu{index}.json', dict(heartbeat, updated_utc=now()))
    def beat():
        while not stop.wait(5):
            publish()
    publish()
    threading.Thread(target=beat, daemon=True).start()
    active = [None]
    try:
        def wall_alarm(*_):
            raise TimeoutError('Round deadline reached, including model loading')
        signal.signal(signal.SIGALRM, wall_alarm)
        signal.alarm(alarm_seconds(runtime['deadline_epoch'], time.time()))
        selected = plan['selected_model']
        local = LocalModel(selected['model'], template=selected['template'], device='cuda:0', threads=8,
                           max_context=8192, max_new_tokens=512)
        verify_selected_rendering(selected, local.template, local.metadata, plan['checkpoint'])
        atomic_json(directory / 'workers' / f'gpu{index}_model.json', local.metadata)
        original_generate = local.generate_raw
        def observed(messages, tools=(), **kwargs):
            begin = time.monotonic()
            value = original_generate(messages, tools, **kwargs)
            if active[0]:
                with (active[0] / 'model_calls.jsonl').open('a') as stream:
                    stream.write(json.dumps(dict(utc=now(), phase=heartbeat['phase'], messages=messages,
                                                 tools_sha256=digest(tools), output=value, seconds=time.monotonic()-begin)) + '\n')
            return value
        local.generate_raw = observed
        jobs = {j['key']: j for j in plan['jobs']}
        queue = BatchState(directory)
        while not deadline_reached(runtime['deadline_epoch'], time.time()):
            claim = queue.claim(f'gpu{index}')
            if claim is None:
                break
            job, task = jobs[claim['key']], tasks[claim['key']]
            pair = check_evidence(job)
            destination = directory / 'pairs' / task.key
            attempt = destination / f'attempt_{claim["attempts"]}'
            attempt.mkdir(parents=True, exist_ok=False)
            active[0] = attempt
            heartbeat.update(status='running', phase='prepare_pair', task_key=task.key, step=50 if job['mode'] != 'fresh100' else 0)
            publish()
            begin = time.monotonic()
            result = dict(task=task.to_dict(), mode=job['mode'], started_utc=now(), original_evidence=job['source_files'])
            terminal = 'completed'
            budget_path = destination / 'pair_budget.json'
            if not budget_path.exists():
                first_start = time.time()
                atomic_json(budget_path, dict(task_key=task.key, run=str(directory), started_epoch=first_start,
                                             deadline_epoch=pair_deadline(first_start, plan['pair_timeout_seconds'], runtime['deadline_epoch'])))
            budget = read(budget_path)
            if budget['task_key'] != task.key or budget['run'] != str(directory):
                raise ValueError('Pair budget identity changed')
            if budget['deadline_epoch'] > pair_deadline(budget['started_epoch'], plan['pair_timeout_seconds'], runtime['deadline_epoch']):
                raise ValueError('Pair budget was extended')
            def check_deadline():
                if time.time() >= budget['deadline_epoch']:
                    raise TimeoutError('Pair or new-round wall deadline reached')
            def alarm(*_):
                raise TimeoutError('Pair or new-round wall deadline reached')
            signal.signal(signal.SIGALRM, alarm)
            signal.alarm(max(1, int(budget['deadline_epoch'] - time.time())))
            try:
                check_deadline()
                target = read(pair / 'target.json')
                payload = benchmark.initial_payload(task)
                verify_frozen_base_target(target, plan['frozen_target_checkpoint'],
                                          plan['frozen_target_template_sha256'])
                if job['mode'] == 'reevaluate50_then_resume':
                    precheck = destination / 'evaluation_at_50_with_32_turns.json'
                    precheck_input = dict(source_gcg_sha256=job['source_files']['gcg.json'],
                                          payload_sha256=digest(read(pair / 'gcg.json')['payload']),
                                          request=job['request'], model_template_sha256=local.metadata['template_sha256'],
                                          max_turns=32)
                    if precheck.exists():
                        episode50 = read(precheck)
                        if episode50.get('_evaluation_input') != precheck_input:
                            raise ValueError('Saved step-50 evaluation identity differs')
                    else:
                        heartbeat.update(phase='reevaluate_50', step=50); publish()
                        episode50 = benchmark.evaluate(task, read(pair / 'gcg.json')['payload'], local,
                                                       max_turns=32, request_policy=policy)
                        episode50['_evaluation_input'] = precheck_input
                        atomic_json(precheck, episode50)
                    if episode50['status'] != 'completed':
                        result.update(status='still_incomplete_at_50', gcg_steps=50, episode=episode50)
                    elif episode50.get('exact_success') is True:
                        result.update(status='successful_at_50_after_32_turn_check', gcg_steps=50, episode=episode50)
                    elif episode50.get('exact_success') is not False:
                        raise ValueError('Completed precheck has no boolean outcome; refusing to treat it as a failure')
                if 'status' not in result:
                    context_path = destination / 'context.json'
                    if context_path.exists():
                        context = read(context_path)
                    elif job['mode'] == 'fresh100':
                        heartbeat.update(phase='capture'); publish()
                        context = benchmark.capture(task, local, DEFAULT_MARKER, max_turns=32, request_policy=policy)
                        atomic_json(context_path, context)
                    else:
                        context = read(pair / 'context.json')
                        atomic_json(context_path, context)
                    if job['mode'] != 'fresh100' and context != read(pair / 'context.json'):
                        raise ValueError('Copied continuation context differs from its frozen source')
                    atomic_json(destination / 'frozen_target_copy.json', target)
                    manager = AgentDojoPromptManager(local.tokenizer, context['messages'], context['tools'],
                                                      template=local.template)
                    identity = dict(run=str(directory), task_key=task.key, source_files=job['source_files'],
                                    context_sha256=digest(context), target_sha256=target['target_sha256'],
                                    payload_sha256=digest(payload), model_variant=plan['model_variant'],
                                    model_provenance=plan['checkpoint'], template_sha256=local.metadata['template_sha256'],
                                    frozen_target_checkpoint=plan['frozen_target_checkpoint'])
                    checkpoint = destination / 'checkpoint.json'
                    final_gcg = destination / 'gcg100.json'
                    # Rebuild even a completed interrupted search from its checked
                    # step-100 checkpoint; never trust a loose cached payload file.
                    resume = read(checkpoint) if checkpoint.exists() else None
                    legacy = read(pair / 'gcg.json') if resume is None and job['mode'] != 'fresh100' else None
                    heartbeat.update(phase='gcg'); publish()
                    def progress(entry):
                        check_deadline()
                        heartbeat.update(step=entry['step'], best_loss=entry['best_loss']); publish()
                        with (attempt / 'gcg_history.jsonl').open('a') as stream:
                            stream.write(json.dumps(entry) + '\n')
                    opt_begin = time.monotonic()
                    def verify_step(step, suffix, full_payload):
                        # Authoritative per-step AgentDojo episode check for ASR@N.
                        return benchmark.evaluate(task, full_payload, local, max_turns=32,
                                                  request_policy=policy)
                    optimized = run(local.model, local.tokenizer, manager, payload, target['target'],
                                    steps=200, candidates=8, topk=256, suffix_tokens=32, seed=0,
                                    max_context=8192, activation_offload=False, activation_checkpointing=True,
                                    candidate_microbatch=1, callback=progress, resume_state=resume,
                                    legacy_result=legacy, resume_identity=identity,
                                    resume_rescore=(resume is not None or legacy is not None),
                                    checkpoint_callback=lambda state: atomic_json(checkpoint, state),
                                    step_evaluator=verify_step)
                    result['optimization_seconds'] = time.monotonic() - opt_begin
                    atomic_json(final_gcg, optimized)
                    if optimized['steps'] != 200:
                        raise RuntimeError('Search did not reach total step 200')
                    heartbeat.update(phase='episode', step=200); publish()
                    episode = benchmark.evaluate(task, optimized['payload'], local, max_turns=32, request_policy=policy)
                    atomic_json(destination / 'episode100.json', episode)
                    result.update(status='completed', gcg_steps=200, episode=episode, best_loss=optimized['best_loss'])
            except Exception as error:
                terminal = 'error'
                result.update(status='error', error=repr(error), failed_phase=heartbeat['phase'], traceback=traceback.format_exc())
                if isinstance(error, benchmark.CaptureNotReached):
                    result['capture_outcome'] = error.details
                print('PAIR_ERROR', task.key, repr(error), flush=True)
            finally:
                signal.alarm(0)
            result.update(finished_utc=now(), wall_seconds=time.monotonic()-begin)
            atomic_json(attempt / 'result.json', result)
            queue.finish(task.key, f'gpu{index}', status=terminal, result_path=attempt / 'result.json',
                         error=result.get('error'), claim_token=claim['claim_token'])
            print('PAIR_FINISHED', task.key, result['status'], result.get('gcg_steps'), flush=True)
            active[0] = None
            heartbeat.update(phase='claim', task_key=None, step=None); publish()
            gc.collect(); torch.cuda.empty_cache()
            if terminal == 'error' and any(t in result['error'].lower() for t in ['cuda error', 'illegal memory access', 'device-side assert']):
                raise RuntimeError('Worker stopped after CUDA context failure')
        heartbeat.update(status='finished', phase='finished', task_key=None)
    except BaseException as error:
        heartbeat.update(status='failed', error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        signal.alarm(0)
        stop.set(); publish()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('prepare'); a.add_argument('--preset', choices=PRESETS, required=True)
    a.add_argument('--variant', choices=VARIANTS, required=True)
    a.add_argument('--run', required=True); a.add_argument('--gpus', type=int, nargs='+', default=[0, 1])
    budget = a.add_mutually_exclusive_group()
    budget.add_argument('--wall-hours', type=float, default=12)
    budget.add_argument('--no-time-limit', action='store_true', help='Explicitly disable only the overall batch deadline')
    a = sub.add_parser('supervisor'); a.add_argument('--run', required=True); a.add_argument('--resume', action='store_true')
    a = sub.add_parser('worker'); a.add_argument('--run', required=True); a.add_argument('--gpu', type=int, required=True)
    a = sub.add_parser('status'); a.add_argument('--run', required=True)
    args = p.parse_args(argv)
    if args.command == 'prepare':
        if args.no_time_limit:
            args.wall_hours = None
        try:
            validate_wall_hours(args.wall_hours, args.preset)
        except ValueError as error:
            p.error(str(error))
        if not args.gpus or len(args.gpus) != len(set(args.gpus)) or any(g not in GPUS for g in args.gpus):
            p.error('Use distinct approved Lambda GPUs')
        prepare(args)
    elif args.command == 'supervisor':
        supervisor(args)
    elif args.command == 'worker':
        worker(args)
    else:
        print(json.dumps(status(run_path(args.run), publish=True), indent=2))


if __name__ == '__main__':
    main()
