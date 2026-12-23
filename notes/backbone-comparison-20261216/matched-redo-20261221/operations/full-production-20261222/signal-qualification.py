"""Bounded RESCAL-only scheduler TERM and exact saved-state restoration proof."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8388608), b''):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def run(command, log, timeout=600):
    with log.open('x') as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout)
    assert result.returncode == 75, result.returncode


def progress(root):
    value = read(root / 'progress.json')
    checkpoint = (root / value['checkpoint']).resolve()
    assert checkpoint.is_relative_to(root.resolve())
    assert sha(checkpoint) == value['checkpoint_sha256']
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', required=True)
    parser.add_argument('--spec-sha256', required=True)
    args = parser.parse_args()
    assert sha(args.spec) == args.spec_sha256
    spec = read(args.spec)
    assert spec['qualification_only'] is True and spec['test_access'] is False
    assert sha(Path(__file__)) == spec['driver_sha256']
    assert sha(spec['config']) == spec['config_sha256']
    assert sha(spec['launcher']) == spec['launcher_sha256']
    assert sha(spec['manifest']) == spec['manifest_sha256']
    manifest = read(spec['manifest'])
    unit = next(row for row in manifest['units'] if row['id'] == 'rescal')
    assert all(spec[key] == unit[key] for key in ('config', 'config_sha256', 'source', 'python'))
    assert Path(spec['output']).resolve().is_relative_to(Path(manifest['campaign']).resolve())
    config = read(spec['config'])
    assert config['backbone']['name'] == 'rescal' and config['phase'] == 'pretrain'
    assert config['maximum_steps'] == 1031000 and config['epochs'] == 250
    root = Path(spec['output'])
    assert not root.exists()
    launcher = Path(str(root) + '.launcher')
    launcher.mkdir(parents=True, exist_ok=True)
    job = os.environ['SLURM_JOB_ID']
    assert re.fullmatch('[0-9]+', job)
    command = ['srun', '--kill-on-bad-exit=1', spec['python'], '-u', str(Path(spec['source']) / 'code/kg_backbone_pilot/run.py'), '--config', spec['config'], '--output', str(root)]
    begun = time.monotonic()
    run(command + ['--pause-at-step', '10'], launcher / 'initial-worker.log')
    initial = progress(root)
    assert initial['step'] == 10 and read(root / 'PAUSED.json')['reason'] == 'intentional_pause'
    write(launcher / 'initial-progress.json', initial)
    with (launcher / 'signal-worker.log').open('x') as stream:
        child = subprocess.Popen(command + ['--pause-at-step', '1000'], stdout=stream, stderr=subprocess.STDOUT)
        try:
            until = time.monotonic() + 600
            while True:
                assert child.poll() is None, 'Worker ended before scheduler signal'
                assert time.monotonic() < until
                log = root / 'updates.jsonl'
                if log.exists():
                    raw = log.read_text()
                    lines = raw.splitlines() if raw.endswith('\n') else raw.splitlines()[:-1]
                    if lines and json.loads(lines[-1])['step'] >= 20:
                        break
                time.sleep(.2)
            steps = subprocess.check_output(['squeue', '--steps', '-h', '-j', job, '-o', '%i'], text=True, timeout=30).splitlines()
            own = [step.strip() for step in steps if re.fullmatch(re.escape(job) + r'\.[0-9]+', step.strip())]
            assert len(own) == 1, own
            request = {'job_id': job, 'step_id': own[0], 'signal': 15, 'time': time.time()}
            write(launcher / 'signal-request.json', request)
            subprocess.run(['scancel', '--signal=TERM', own[0]], check=True, capture_output=True, text=True, timeout=30)
            result = child.wait(timeout=180)
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=10)
    assert result == 75
    paused = read(root / 'PAUSED.json')
    assert paused['reason'] == 'signal_or_deadline' and 15 in paused['signals']
    elapsed = time.time() - request['time']
    assert elapsed < 180
    saved = progress(root)
    assert 20 <= saved['step'] < 1000 and paused['step'] == saved['step']
    write(launcher / 'signal-paused.json', paused)
    write(launcher / 'signal-progress.json', saved)
    proofs_before = set(root.glob('restore-proof-*.json'))
    assert len(proofs_before) == 1
    first = read(next(iter(proofs_before)))
    assert first['step'] == 10 and first['full_state_exact']['exact'] is True and first['rng_exact'] is True
    run(command + ['--pause-at-step', str(saved['step'] + 10)], launcher / 'resume-worker.log')
    terminal = progress(root)
    assert terminal['step'] == saved['step'] + 10
    assert read(root / 'PAUSED.json')['reason'] == 'intentional_pause'
    proofs = set(root.glob('restore-proof-*.json')) - proofs_before
    assert len(proofs) == 1
    proof_path = next(iter(proofs))
    proof = read(proof_path)
    assert proof['step'] == saved['step'] and proof['full_state_exact']['exact'] is True and proof['rng_exact'] is True
    write(launcher / 'SIGNAL-QUALIFICATION.json', {'passed': True, 'qualification_only': True, 'job_id': job, 'spec_sha256': args.spec_sha256,
        'config_sha256': spec['config_sha256'], 'driver_sha256': spec['driver_sha256'], 'scheduler_TERM_delivered': True,
        'signal_request': request, 'signal_to_exit_seconds': elapsed, 'initial_step': 10, 'paused_step': saved['step'],
        'paused_checkpoint_sha256': saved['checkpoint_sha256'], 'terminal_step': terminal['step'],
        'terminal_checkpoint_sha256': terminal['checkpoint_sha256'], 'restore_proof_sha256': sha(proof_path),
        'full_state_exact': True, 'rng_exact': True, 'elapsed_seconds': time.monotonic() - begun,
        'uninterrupted_terminal_equivalence': False, 'same_allocation': True, 'test_access': False, 'independent_review_required': True})


if __name__ == '__main__':
    main()
