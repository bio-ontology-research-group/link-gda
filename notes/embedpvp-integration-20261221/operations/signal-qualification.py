"""Signal this qualification's own Slurm step, verify pause, and resume once."""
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--python', required=True)
    parser.add_argument('--worker', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    root = Path(args.output)
    assert not root.exists()
    job = os.environ['SLURM_JOB_ID']
    assert re.fullmatch('[0-9]+', job)
    config = json.loads(Path(args.config).read_text())
    assert config['purpose'] == 'qualification' and config['maximum_steps'] == 200
    assert config['checkpoint_every_updates'] == 10
    launcher = Path(str(root) + '.launcher')
    launcher.mkdir(parents=True, exist_ok=True)
    command = ['srun', '--kill-on-bad-exit=1', args.python, '-u', args.worker, '--config', args.config, '--output', str(root)]
    started = time.time()
    with (launcher / 'signal-worker.log').open('w') as stream:
        child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
        try:
            while True:
                assert child.poll() is None, 'Worker exited before a positive durable checkpoint'
                assert time.time() - started < 900, 'No positive durable checkpoint within900seconds'
                if (root / 'progress.json').exists():
                    before = json.loads((root / 'progress.json').read_text())
                    if before['step'] >= 10:
                        break
                time.sleep(0.2)
            assert 0 < before['step'] < 200
            steps = subprocess.check_output(['squeue', '--steps', '-h', '-j', job, '-o', '%i'], text=True).splitlines()
            targets = [step.strip() for step in steps if re.fullmatch(re.escape(job) + r'\.[0-9]+', step.strip())]
            assert len(targets) == 1, targets
            target = targets[0]
            request = {'job_id': job, 'step_id': target, 'signal': 'TERM', 'time': time.time(), 'durable_step_before_signal': before['step']}
            (launcher / 'signal-request.json').write_text(json.dumps(request, indent=2) + '\n')
            subprocess.run(['scancel', '--signal=TERM', target], check=True, capture_output=True, text=True, timeout=30)
            result = child.wait(timeout=120)
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=10)
    assert result == 75, result
    paused = json.loads((root / 'PAUSED.json').read_text())
    assert paused['reason'] == 'signal' and any(item['signal'] == 15 for item in paused['signals'])
    progress = json.loads((root / 'progress.json').read_text())
    checkpoint = (root / progress['checkpoint']).resolve()
    assert checkpoint.is_relative_to(root.resolve())
    assert sha(checkpoint) == progress['checkpoint_sha256']
    assert before['step'] <= progress['step'] < 200
    assert paused['consistent_exit_receipt_time'] - request['time'] < 60
    (launcher / 'signal-paused.json').write_text(json.dumps(paused, indent=2) + '\n')
    with (launcher / 'resume-worker.log').open('w') as stream:
        resumed = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=900)
    assert resumed.returncode == 0
    complete = json.loads((root / 'COMPLETE.json').read_text())
    assert complete['steps'] == 200
    proofs = list(root.glob('restore-proof-*.json'))
    assert len(proofs) == 1
    proof = json.loads(proofs[0].read_text())
    assert proof['all_state_exact']['exact'] is True
    receipt = {'job_id': job, 'qualification_only': True, 'independent_review_required': True, 'scheduler_TERM_delivered': True,
               'signal_request': request, 'paused_step': paused['step'], 'signal_to_pause_seconds': paused['consistent_exit_receipt_time'] - request['time'],
               'paused_checkpoint_sha256': progress['checkpoint_sha256'], 'restored_exact': True, 'terminal_steps': 200,
               'restore_proof_sha256': sha(proofs[0]), 'complete_sha256': sha(root / 'COMPLETE.json'), 'elapsed_seconds': time.time() - started}
    (launcher / 'SIGNAL-QUALIFICATION.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    main()
