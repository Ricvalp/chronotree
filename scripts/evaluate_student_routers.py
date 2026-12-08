#!/usr/bin/env python3
"""Evaluate router checkpoints on all numbered snapshots from a trained specialist."""

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlparse

from stmem.config import source_revision
from stmem.evaluation import student_router_sweep as coordinator
from stmem.training.checkpoints import atomic_json


VARIANTS = ('random_packet', 'router_5k', 'router_10k')
AXIS = 'router_eval/checkpoint_step'


def training_run_identity(run_dir):
    info = coordinator.read(run_dir / 'tracking.json')
    if info.get('job_type') != 'compact' or not info.get('id') or not info.get('project'):
        raise ValueError(f'No compact training W&B identity in {run_dir}/tracking.json')
    if info.get('status') in {'initializing', 'running'} and not (run_dir / 'complete.json').exists():
        raise ValueError(f'The training run still appears active: {run_dir}/tracking.json')
    entity = info.get('entity')
    if not entity:
        # A run created in a default entity can have entity=null in the local receipt.
        parts = urlparse(info.get('url') or '').path.strip('/').split('/')
        if len(parts) < 4 or parts[-3:] != [info['project'], 'runs', info['id']]:
            raise ValueError(f'Cannot resolve the original W&B entity from {run_dir}/tracking.json')
        entity = parts[-4]
    return {'id': info['id'], 'project': info['project'], 'entity': entity}


def publish_completed(output, run_dir, episodes, source_sha, identity, ledger):
    import wandb

    protocol_file = output / 'protocol.json'
    if not protocol_file.is_file():
        return
    protocol = coordinator.read(protocol_file)
    if (protocol['run_dir'] != str(run_dir) or len(protocol['planned']) != episodes
            or protocol['source_sha256'] != source_sha):
        raise ValueError(f'Existing sweep has a different training directory, episode panel or source: {protocol_file}')
    fresh = {}
    rows = []
    for panel in sorted(output.glob('step_*')):
        step_match = coordinator.NUMBERED.fullmatch(panel.name + '.pt')
        if not step_match:
            continue
        for variant in VARIANTS:
            receipt = panel / f'{variant}_result.json'
            if not receipt.is_file():
                continue
            # The coordinator publishes this atomically only after validating the full roster and hashes.
            result = coordinator.read(receipt)
            if (result['step'] != int(step_match[1]) or result['variant'] != variant
                    or result['episodes'] != episodes):
                raise ValueError(f'Mismatched evaluation receipt: {receipt}')
            key = f'{panel.name}/{variant}'
            manifest = result['manifest_sha256']
            if key in ledger['published']:
                if manifest != ledger['published'][key]:
                    raise ValueError(f'Published evaluation changed: {receipt}')
                continue
            metrics = {f'router_eval/{variant}_{metric}': result[metric]
                       for metric in ('success_rate', 'macro_success', 'episodes', 'timeouts')}
            metrics[f'router_eval/{variant}_timeout_rate'] = result['timeouts'] / episodes
            # W&B appends at the next internal history index. These historical student
            # steps belong exclusively on the evaluation axis in this same history row.
            rows.append({AXIS: result['step'], **metrics})
            fresh[key] = manifest
    if not rows:
        return
    run = wandb.init(**identity, mode='online', resume='must', dir=str(output),
                     settings=wandb.Settings(console='off', disable_git=True, disable_code=True,
                                             x_disable_stats=True, x_disable_meta=True))
    try:
        run.define_metric(AXIS, hidden=True)
        run.define_metric('router_eval/*', step_metric=AXIS, step_sync=False)
        print(f'Appending {len(rows)} completed router evaluation(s) to {run.url}', flush=True)
        for row in rows:
            run.log(row)
    finally:
        # The student has already finished; a simulator failure belongs to the sweep.
        run.finish(exit_code=0)
    updated = {**ledger, 'published': {**ledger['published'], **fresh}}
    atomic_json(updated, output / 'training_wandb.json')
    ledger.update(updated)


def attached_sweep(options, forwarded):
    run_dir = options.run_dir.resolve(strict=True)
    output = (options.output or run_dir / 'router_sweep').resolve()
    output.mkdir(parents=True, exist_ok=True)
    identity = training_run_identity(run_dir)
    source_sha = source_revision()['source_sha256']
    # Concurrent attachment by two processes can clobber the training run's W&B history cursor.
    with (run_dir / 'router_sweep_wandb.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = output / 'training_wandb.json'
        ledger = coordinator.read(path) if path.is_file() else {'training_run': identity, 'published': {}}
        if ledger['training_run'] != identity:
            raise ValueError(f'Original training W&B identity changed for {path}')
        # Keep evaluation subprocess telemetry disabled. Brief publishing sessions append
        # to the original run only when completed, validated results are available.
        command = [sys.executable, '-u', str(Path(__file__).resolve()), *forwarded]
        print(f'Starting checkpoint sweep for {run_dir}', flush=True)
        proc = subprocess.Popen(command, env={**os.environ, 'WANDB_MODE': 'disabled'})
        defer_publication = False
        try:
            while proc.poll() is None:
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    if not defer_publication:
                        try:
                            publish_completed(output, run_dir, options.episodes, source_sha, identity, ledger)
                        except Exception as exc:
                            print(f'Deferring W&B publication until evaluation exits: {exc}', file=sys.stderr, flush=True)
                            defer_publication = True
            publish_completed(output, run_dir, options.episodes, source_sha, identity, ledger)
            if proc.returncode:
                raise subprocess.CalledProcessError(proc.returncode, command)
            if not (output / 'protocol.json').is_file():
                raise RuntimeError(f'Sweep exited successfully without writing its protocol in {output}')
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--include-random', action='store_true', help='Fill any missing matched random evaluations')
    parser.add_argument('--num-gpus', type=int, default=4)
    parser.add_argument('--workers-per-gpu', type=int, default=4)
    parser.add_argument('--episodes', type=int, default=200)
    parser.add_argument('--log-to-training-run', action='store_true',
                        help='Append completed outcomes to this finished student’s original online W&B run')
    options = parser.parse_args(argv)
    if options.log_to_training_run:
        attached_sweep(options, [arg for arg in argv if arg != '--log-to-training-run'])
    else:
        coordinator.main(argv)


if __name__ == '__main__':
    main()
