"""Bounded site-local allocation controller; dry plan by default, no scientific acceptance."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8388608), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    temp = path.with_suffix('.tmp')
    with temp.open('w') as stream:
        json.dump(value, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def call(args):
    return subprocess.run(args, check=True, capture_output=True, text=True, timeout=120).stdout.strip()


def queue_state(job):
    args = ['squeue', '-h', '-j', job, '-o', '%T']
    result = subprocess.run(args, capture_output=True, text=True, timeout=120)
    if result.returncode:
        if not result.stdout.strip() and result.stderr.strip() in (
            'slurm_load_jobs error: Invalid job id specified',
            'squeue: error: slurm_load_jobs error: Invalid job id specified',
        ):
            return ''
        result.check_returncode()
    return result.stdout.strip()


def contained(root, relative):
    path = (root / relative).resolve()
    assert path.is_relative_to(root.resolve()), relative
    return path


def validate_unit(unit):
    config = read(unit['config'])
    assert sha(unit['config']) == unit['config_sha256']
    assert sha(unit['launcher']) == unit['launcher_sha256']
    assert config['backbone']['name'] in ('rescal', 'transe', 'distmult', 'conve', 'rotate')
    assert config['seed'] == 0 and config['test_access'] is False and config['recipe_reviewed'] is True
    assert config['scope'] == {'cohort': 'main', 'modality': 'PFS', 'fold': 0, 'taxonomy_mode': 'original'}
    assert set(unit['runtime']) == {'torch', 'cuda', 'gpu'}
    assert config['phase'] == unit['phase']
    assert 0 < config['maximum_seconds'] <= 9600
    for name, digest in config['source_hashes'].items():
        assert sha(contained(Path(unit['source']) / 'code', name)) == digest
    assert Path(unit['python']).is_file()
    return config


def checkpoint(unit, config, start_step):
    root = Path(unit['output'])
    progress = read(root / 'progress.json')
    identity = read(root / 'identity.json')
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
    assert identity['config'] == config
    assert digest == progress['identity_sha256']
    for key, value in unit['runtime'].items():
        assert identity[key] == value, (key, identity[key], value)
    assert sha(contained(root, progress['checkpoint'])) == progress['checkpoint_sha256']
    assert progress['step'] > start_step
    assert progress['step'] <= config['maximum_steps']
    return progress


def tick(manifest, state, save, manifest_path, manifest_sha):
    for unit in manifest['units']:
        row = state['units'][unit['id']]
        config = validate_unit(unit)
        if row['status'] in ('COMPLETE', 'ATTENTION'):
            continue
        if row.get('job'):
            job = row['job']
            queued = queue_state(job)
            if queued:
                row['scheduler_state'] = queued
                continue
            accounting = call(['sacct', '-X', '-nP', '-j', job, '-o', 'JobIDRaw,State,ExitCode'])
            records = [line.split('|') for line in accounting.splitlines() if line.split('|')[0] == job]
            if not records:
                row.setdefault('accounting_missing_since', time.time())
                if time.time() - row['accounting_missing_since'] > 600:
                    row.update(status='ATTENTION', reason='terminal accounting absent for 600 seconds')
                continue
            row.pop('accounting_missing_since', None)
            _, status, exitcode, *_ = records[0]
            row['scheduler_state'] = status
            exitpath = Path(unit['output'] + '.launcher') / ('exit-' + job + '.txt')
            if status == 'COMPLETED' and exitcode == '0:0' and exitpath.is_file() and exitpath.read_text().strip() == '0':
                receipt = read(Path(unit['output']) / 'COMPLETE.json')
                progress = checkpoint(unit, config, -1)
                assert receipt['identity_sha256'] == progress['identity_sha256']
                assert receipt['step'] == config['maximum_steps'] == progress['step']
                for name, digest in receipt['files'].items():
                    assert sha(contained(Path(unit['output']), name)) == digest
                row.update(status='COMPLETE', complete_sha256=sha(Path(unit['output']) / 'COMPLETE.json'))
                save()
                continue
            if status != 'FAILED' or exitcode != '75:0' or not exitpath.is_file() or exitpath.read_text().strip() != '75':
                row.update(status='ATTENTION', reason='no retry for scheduler failure/cancellation', exitcode=exitcode)
                save()
                continue
            progress = checkpoint(unit, config, row['start_step'])
            paused = read(Path(unit['output']) / 'PAUSED.json')
            assert paused['step'] == progress['step'] and paused['reason'] in ('signal_or_deadline', 'interrupted_evaluation', 'finalization_deadline')
            row.update(status='READY', start_step=progress['step'], prior_job=job)
            row.pop('job')
            save()
        if row['status'] != 'READY':
            continue
        if row['allocations'] >= manifest['maximum_allocations']:
            row.update(status='ATTENTION', reason='allocation bound reached')
            save()
            continue
        site_lock = Path('/mnt/data/u/zhapacfp/link-gda/.orix-user-submission.lock').open('a')
        with site_lock:
            fcntl.flock(site_lock, fcntl.LOCK_EX)
            live = call(['squeue', '--array', '-h', '-u', manifest['user'], '-o', '%i'])
            if len(live.splitlines()) >= manifest['maximum_user_jobs']:
                continue
            if row['allocations'] == 0:
                assert not Path(unit['output']).exists(), 'unowned output appeared before first submission'
            admission_result = call([unit['python'], unit['admission'], '--manifest', str(manifest_path), '--manifest-sha256', manifest_sha, '--unit', unit['id']])
            row['latest_admission'] = json.loads(admission_result)
            name = unit['job_name']
            assert not call(['squeue', '--array', '-h', '-u', manifest['user'], '-n', name, '-o', '%i']), 'duplicate job name'
            logroot = Path(unit['output'] + '.launcher')
            logroot.mkdir(parents=True, exist_ok=True)
            row.update(status='SUBMITTING', submit_intent_at=time.time())
            save()
            args = ['sbatch', '--parsable', '--account=' + manifest['account'], '--job-name=' + name,
                    '--output=' + str(logroot / '%j.out'), '--error=' + str(logroot / '%j.err'),
                    unit['launcher'], unit['python'], unit['source'], unit['config'], unit['output'], unit['admission'], str(manifest_path), manifest_sha, unit['id']]
            answer = call(args)
            assert re.fullmatch(r'[0-9]+(?:;[^\s]+)?', answer), answer
            row.update(status='ACTIVE', job=answer.split(';')[0], allocations=row['allocations'] + 1)
            row.setdefault('job_ids', []).append(row['job'])
            save()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--state', required=True)
    parser.add_argument('--go')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    manifest = read(args.manifest)
    digest = sha(args.manifest)
    assert manifest['planning_only'] is False and manifest['authorized_execution'] is True
    assert sha(Path(__file__)) == manifest['controller_sha256']
    assert manifest['signal_qualification_accepted'] is True
    assert sha(manifest['signal_qualification_receipt']) == manifest['signal_qualification_receipt_sha256']
    assert sha(manifest['signal_independent_review']) == manifest['signal_independent_review_sha256']
    signal_review = read(manifest['signal_independent_review'])
    assert signal_review['passed'] is True
    assert signal_review['signal_qualification_receipt_sha256'] == manifest['signal_qualification_receipt_sha256']
    assert 1 <= manifest['maximum_allocations'] <= 64
    assert manifest['site'] in ('orix', 'ibex')
    assert 1 <= manifest['maximum_user_jobs'] <= (8 if manifest['site'] == 'orix' else 24)
    assert 1 <= len(manifest['units']) <= 5
    assert len({u['id'] for u in manifest['units']}) == len(manifest['units'])
    for unit in manifest['units']:
        validate_unit(unit)
    if not args.execute:
        print(json.dumps({'launch': False, 'manifest_sha256': digest, 'units': [u['id'] for u in manifest['units']]}))
        return
    go = read(args.go)
    assert go['authorized_execution'] is True and go['manifest_sha256'] == digest
    state_root = Path(args.state)
    state_root.mkdir(parents=True, exist_ok=True)
    lock = (state_root / 'lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_path = state_root / 'state.json'
    if state_path.exists():
        state = read(state_path)
        assert state['manifest_sha256'] == digest
        assert not any(u['status'] == 'SUBMITTING' for u in state['units'].values()), 'ambiguous submission: manual reconciliation required'
    else:
        assert all(not Path(u['output']).exists() for u in manifest['units']), 'fresh campaign output required'
        state = {'manifest_sha256': digest, 'started_at': time.time(), 'units': {u['id']: {'status': 'READY', 'allocations': 0, 'start_step': 0} for u in manifest['units']}}
    def save():
        state['updated_at'] = time.time()
        write(state_path, state)
    save()
    for _ in range(30240):
        if time.time() - state['started_at'] >= 21 * 86400:
            write(state_root / 'ATTENTION.json', {'reason': 'twenty-one-day wallclock bound', 'state': state})
            return
        try:
            tick(manifest, state, save, Path(args.manifest).resolve(), digest)
            save()
        except Exception as error:
            write(state_root / 'ATTENTION.json', {'time': time.time(), 'error': repr(error), 'manifest_sha256': digest})
            raise
        statuses = {u['status'] for u in state['units'].values()}
        if statuses <= {'COMPLETE', 'ATTENTION'}:
            write(state_root / ('DONE.json' if statuses == {'COMPLETE'} else 'ATTENTION.json'), state)
            return
        time.sleep(60)
    write(state_root / 'ATTENTION.json', {'reason': 'twenty-one-day controller bound', 'state': state})


if __name__ == '__main__':
    main()
