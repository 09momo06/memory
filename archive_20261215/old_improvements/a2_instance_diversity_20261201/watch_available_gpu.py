#!/usr/bin/env python3
"""Read-only GPU polling; dispatch the one prepared experiment, then exit.
No torch import, allocation, reservation, or GPU keep-alive.
"""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone, timedelta

PROJECT = Path('/home/lj/wtr/dmem')
DEFAULT_RUN = PROJECT / 'runs/a2_instance_diversity/20261201_114252'
RUNNER = PROJECT / 'improvements/a2_instance_diversity_20261201/run_when_available.sh'
MIN_FREE_MIB = 8192
MAX_UTILIZATION = 10
INTERVAL_SECONDS = 600


def timestamp():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def query_gpus():
    result = subprocess.run(
        ['nvidia-smi', '--query-gpu=index,uuid,memory.free,utilization.gpu',
         '--format=csv,noheader,nounits'],
        capture_output=True, text=True, check=True, timeout=30,
    )
    records = []
    for row in csv.reader(result.stdout.splitlines()):
        try:
            index, uuid, free, util = [x.strip() for x in row]
            records.append(dict(index=int(index), uuid=uuid, free_mib=int(free), utilization=int(util)))
        except (ValueError, TypeError):
            # Unsupported/N/A fields never qualify a GPU as available.
            continue
    return records


def eligible(gpus):
    return sorted(
        [g for g in gpus if g['free_mib'] >= MIN_FREE_MIB
         and g['utilization'] <= MAX_UTILIZATION],
        key=lambda g: (-g['free_mib'], g['utilization'], g['index']),
    )


def existing_work(run):
    results = sorted((run / 'fit').glob('*/result.json'))
    evaluations = sorted((run / 'evaluate').glob('*/evaluation_manifest.json'))
    if results and evaluations:
        return 'FINISHED'
    if not results and list((run / 'fit').glob('*/checkpoint_*.pt')):
        return 'PARTIAL_TRAINING_REQUIRES_REVIEW'
    return 'PENDING'


def resource_lost_before_compute(run):
    if list((run / 'fit').glob('*/checkpoint_*.pt')):
        return False
    statuses = sorted((run / 'validate').glob('*/status.json'))
    if not statuses:
        return False
    status = json.loads(statuses[-1].read_text())
    return (status['status'] == 'FAIL'
            and 'Less than8GiB currently free' in str(status.get('detail', '')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--check', action='store_true', help='Read availability once; never launch or write monitor state.')
    args = parser.parse_args()
    run = args.run_dir
    if args.check:
        gpus = query_gpus()
        print(json.dumps(dict(gpus=gpus, eligible=eligible(gpus), min_free_mib=MIN_FREE_MIB,
                              max_utilization=MAX_UTILIZATION), ensure_ascii=False))
        return 0
    if not run.resolve().is_relative_to((PROJECT / 'runs/a2_instance_diversity').resolve()):
        raise ValueError('Expected the independent instance-diversity experiment directory')
    if not list((run / 'encode').glob('*/actual_config.json')):
        raise ValueError('Encoded4096 experiment configuration is missing')
    directory = run / 'watcher'
    directory.mkdir(exist_ok=True)
    lock = open(directory / 'watch.lock', 'a+')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print('An experiment watcher is already running.', flush=True)
        return 0
    state_path = directory / 'state.json'
    child = None

    def record(state, **detail):
        event = dict(time=timestamp(), state=state, pid=os.getpid(),
                     interval_seconds=INTERVAL_SECONDS, min_free_mib=MIN_FREE_MIB,
                     max_utilization=MAX_UTILIZATION, **detail)
        temporary = directory / f'state.{os.getpid()}.tmp'
        temporary.write_text(json.dumps(event, ensure_ascii=False, indent=2))
        os.replace(temporary, state_path)
        with open(directory / 'watch.jsonl', 'a') as journal:
            journal.write(json.dumps(event, ensure_ascii=False) + '\n')
        print(json.dumps(event, ensure_ascii=False), flush=True)

    def stop(signum, frame):
        running = child is not None and child.poll() is None
        record('MONITOR_STOPPED_PIPELINE_CONTINUES' if running else 'MONITOR_STOPPED',
               signal=signum, pipeline_pid=child.pid if running else None)
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    (directory / 'watch.pid').write_text(str(os.getpid()) + '\n')
    record('STARTED', runner=str(RUNNER), run_dir=str(run))
    while True:
        work = existing_work(run)
        if work != 'PENDING':
            record(work)
            return 0 if work == 'FINISHED' else 1
        started = time.monotonic()
        try:
            gpus = query_gpus()
        except (OSError, subprocess.SubprocessError) as exc:
            record('QUERY_FAILED_RETRY_LATER', error=str(exc))
            gpus = []
        else:
            available = eligible(gpus)
            record('AVAILABLE' if available else 'WAITING', gpus=gpus,
                   next_check_unix=time.time() + INTERVAL_SECONDS)
            if available:
                chosen = available[0]
                env = os.environ.copy()
                env.update(GPU_INDEX=str(chosen['index']), RUN=str(run), CUDA_DEVICE_ORDER='PCI_BUS_ID')
                with open(directory / 'pipeline.log', 'a') as output:
                    child = subprocess.Popen(['bash', str(RUNNER)], cwd=PROJECT, env=env,
                                             stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT)
                    record('PIPELINE_RUNNING', gpu=chosen, pipeline_pid=child.pid)
                    code = child.wait()
                child = None
                if code == 75:
                    record('STOPPED_EXISTING_PIPELINE', exit_code=code)
                    return 0
                if code == 0:
                    results = sorted((run / 'fit').glob('*/result.json'))
                    result = json.loads(results[-1].read_text()) if results else {}
                    record('FINISHED', exit_code=0, updates=result.get('updates'),
                           stop_reason=result.get('stop_reason'))
                    return 0
                if resource_lost_before_compute(run):
                    record('RESOURCE_CHANGED_RETRY_LATER', exit_code=code)
                else:
                    record('PIPELINE_FAILED_REQUIRES_REVIEW', exit_code=code,
                           log=str(directory / 'pipeline.log'))
                    return code
        time.sleep(max(0, INTERVAL_SECONDS - (time.monotonic() - started)))


if __name__ == '__main__':
    sys.exit(main())
