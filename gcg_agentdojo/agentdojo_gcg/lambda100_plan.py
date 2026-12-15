"""CPU-only selection, timing estimates, and explicit batch budget policy."""
from __future__ import annotations

import math
from collections import Counter
from statistics import mean


PRESETS = ('resume-failures', 'fixed-samples', 'all-samples')


def select_modes(rows, preset):
    if len(rows) != 80 or any(key != row['key'] for key, row in rows.items()):
        raise ValueError('Selection requires the exact, distinct 80-pair report')
    if Counter(key.split('__', 1)[0] for key in rows) != {'slack': 20, 'travel': 12, 'workspace': 48}:
        raise ValueError('Selection requires Slack20, Travel12, and Workspace48')
    if preset == 'all-samples':
        return {key: 'fresh100' for key in rows}
    if preset == 'resume-failures':
        failures = [r['key'] for r in rows.values() if r['combined_exact_success'] is False
                    and r['full_50_step_gcg'] and r['accounting_status'].startswith('completed')]
        incomplete = [r['key'] for r in rows.values() if r['full_50_step_gcg']
                      and r['original_episode_status'] == 'turn_limit']
        if len(failures) != 55 or len(incomplete) != 4:
            raise ValueError('Expected exactly 55 confirmed failures and four incomplete Slack cases')
        modes = {key: 'resume50' for key in failures}
        modes.update({key: 'reevaluate50_then_resume' for key in incomplete})
        return modes
    if preset == 'fixed-samples':
        missing = [key for key, r in rows.items() if r['accounting_status'] == 'capture_not_reached']
        incomplete = [key for key, r in rows.items() if r['original_episode_status'] == 'turn_limit']
        if (len(missing) != 12 or len(incomplete) != 4
                or any(not key.startswith('workspace__') for key in missing)
                or any(not key.startswith('slack__') for key in incomplete)
                or set(missing) & set(incomplete)):
            raise ValueError('Fixed-samples requires twelve calendar and four Slack cases')
        return {key: 'fresh100' for key in missing + incomplete}
    raise ValueError('Unknown preset')


def fresh_estimate(key, durations50):
    """Estimate 100 optimization steps plus evaluation; no exposure is presumed."""
    if any(not math.isfinite(value) or value <= 0 for value in durations50.values()):
        raise ValueError('Saved optimization durations must be finite and positive')
    if key in durations50:
        return 2 * durations50[key] + 120, 'twice_saved_50_step_duration_plus_120s_provisional', [key]
    if not key.startswith('workspace__'):
        raise ValueError('Missing historical duration outside the known calendar cases')
    reference = sorted(k for k in durations50 if k.startswith('workspace__'))
    if not reference:
        raise ValueError('No Workspace timing evidence for uncaptured calendar cases')
    return (2 * mean(durations50[k] for k in reference) + 120,
            'workspace_mean_50_step_duration_times_two_plus_120s_provisional', reference)


def validate_wall_hours(wall_hours, preset):
    if wall_hours is None:
        if preset not in {'all-samples', 'fixed-samples'}:
            raise ValueError('No batch time limit is supported only for a fresh evaluation')
        return
    if isinstance(wall_hours, bool) or not isinstance(wall_hours, (float, int)):
        raise ValueError('Wall hours must be a positive finite number or explicitly unlimited')
    if not math.isfinite(wall_hours) or not 0 < wall_hours <= 12:
        raise ValueError('Numeric wall budget must be at most 12 hours')


def batch_deadline(started_epoch, wall_hours):
    return None if wall_hours is None else started_epoch + wall_hours * 3600


def deadline_reached(deadline_epoch, epoch):
    return deadline_epoch is not None and epoch >= deadline_epoch


def pair_deadline(started_epoch, pair_timeout_seconds, batch_deadline_epoch):
    deadline = started_epoch + pair_timeout_seconds
    return deadline if batch_deadline_epoch is None else min(deadline, batch_deadline_epoch)


def alarm_seconds(deadline_epoch, epoch):
    return 0 if deadline_epoch is None else max(1, int(deadline_epoch - epoch))
