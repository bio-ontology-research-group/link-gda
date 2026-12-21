"""Execute one explicitly frozen bounded GPU qualification inside an allocated job."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight', required=True)
    parser.add_argument('--spec', required=True)
    parser.add_argument('--spec-sha256', required=True)
    args = parser.parse_args()
    assert 'SLURM_JOB_ID' in os.environ
    assert hashlib.sha256(Path(args.spec).read_bytes()).hexdigest() == args.spec_sha256
    spec = json.loads(Path(args.spec).read_text())
    assert hashlib.sha256(Path(args.preflight).read_bytes()).hexdigest() == spec['preflight_sha256']
    assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest() == spec['driver_sha256']
    assert 1 <= spec['pause_at_step'] <= 1000
    receipt_root = Path(spec['output'] + '.launcher')
    receipt_root.mkdir(parents=True, exist_ok=True)
    job = os.environ['SLURM_JOB_ID']
    check = subprocess.run([sys.executable, args.preflight, '--spec', args.spec, '--spec-sha256', args.spec_sha256, '--gpu-check'], capture_output=True, text=True)
    (receipt_root / ('preflight-' + job + '.txt')).write_text(check.stdout + check.stderr)
    check.check_returncode()
    allocation = subprocess.check_output(['scontrol', 'show', 'job', job], text=True)
    (receipt_root / ('allocation-' + job + '.txt')).write_text(allocation)
    started = time.time()
    config = json.loads(Path(spec['config']).read_text())
    steps = [500, 1000] if config['backbone']['name'] in ('rescal', 'conve') else [1000]
    assert spec['pause_at_step'] == 1000 and spec['qualification_stop_steps'] == steps
    legs = []
    result = None
    for stop_step in steps:
        leg_started = time.time()
        result = subprocess.run([sys.executable, '-u', str(Path(spec['source']) / 'code/kg_backbone_pilot/run.py'), '--config', spec['config'], '--output', spec['output'], '--pause-at-step', str(stop_step)])
        leg = {'stop_step': stop_step, 'started_at': leg_started, 'ended_at': time.time(), 'returncode': result.returncode}
        legs.append(leg)
        (receipt_root / ('legs-' + job + '.json')).write_text(json.dumps(legs, indent=2) + '\n')
        if result.returncode != 75:
            break
        progress = json.loads((Path(spec['output']) / 'progress.json').read_text())
        paused = json.loads((Path(spec['output']) / 'PAUSED.json').read_text())
        assert progress['step'] == paused['step'] == stop_step and paused['reason'] == 'intentional_pause'
    assert result is not None
    continuation_verified = False
    if len(steps) == 2 and result.returncode == 75:
        proofs = [json.loads(p.read_text()) for p in Path(spec['output']).glob('restore-proof-*.json')]
        continuation_verified = any(p['step'] == 500 and p['rng_exact'] is True and p['full_state_exact']['exact'] is True for p in proofs)
        assert continuation_verified
    (receipt_root / ('exit-' + job + '.txt')).write_text(str(result.returncode) + '\n')
    (receipt_root / ('qualification-' + job + '.json')).write_text(json.dumps({'job_id': job, 'spec_sha256': args.spec_sha256, 'started_at': started, 'ended_at': time.time(), 'returncode': result.returncode, 'expected_exit': 75, 'legs': legs, 'mid_epoch_continuation_verified': continuation_verified, 'independent_review_required': True}, indent=2) + '\n')
    raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
