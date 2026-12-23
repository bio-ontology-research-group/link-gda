"""Bounded suite-worker controller; completed artifacts still require independent acceptance."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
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
    path = Path(path)
    temp = path.with_suffix('.tmp')
    with temp.open('w') as stream:
        json.dump(value, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def call(args):
    return subprocess.run(args, check=True, capture_output=True, text=True, timeout=120).stdout.strip()


def contained(root, name):
    result = (Path(root) / name).resolve()
    assert result.is_relative_to(Path(root).resolve()), name
    return result


def validate(unit):
    assert unit['phase'] == 'query'
    config = read(unit['config'])
    for name in ('config', 'launcher', 'worker'):
        assert sha(unit[name]) == unit[name + '_sha256'], name
    assert config['seed'] == 0 and config['purpose'] == 'production'
    assert config['test_evaluation'] is False and config['phase'] == 'train'
    assert config['maximum_steps'] == (1055750 if unit['phase'] == 'pretrain' else 20000)
    assert 0 < config['maximum_seconds'] <= (10200 if unit['phase'] == 'pretrain' else 13200)
    assert sha(config['protocol_path']) == config['protocol_sha256']
    for name, digest in config['source_hashes'].items():
        assert sha(contained(Path(unit['worker']).parent, name)) == digest, name
    for name, digest in config['reference_hashes'].items():
        assert sha(contained(Path(unit['worker']).parent.parent / 'references', name)) == digest, name
    if unit['phase'] == 'pretrain':
        data = Path(config['data_dir'])
        assert sha(data / 'COMPLETE.json') == config['data_complete_sha256']
        for name, record in read(data / 'COMPLETE.json')['files'].items():
            assert sha(contained(data, name)) == (record['sha256'] if isinstance(record, dict) else record), name
    assert Path(unit['python']).is_file()
    return config


def progress(unit, config, minimum_step):
    root = Path(unit['output'])
    value = read(root / 'progress.json')
    identity = read(root / 'identity.json')
    digest = hashlib.sha256((json.dumps(identity, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()).hexdigest()
    assert digest == value['identity_sha256']
    assert identity['config_sha256'] == unit['config_sha256']
    assert minimum_step < value['step'] <= config['maximum_steps']
    name = value.get('checkpoint', value.get('path'))
    expected = value.get('checkpoint_sha256', value.get('sha256'))
    assert name and expected
    assert sha(contained(root, name)) == expected
    return value


def admit_inputs(unit, config):
    assert config['pretrained_sha256'] == '3948f26b5408943ecb708865d4528242a2509f28fa22fd8d6b8e362c0f0e29ed'
    assert sha(config['pretrained_checkpoint']) == config['pretrained_sha256']
    data = Path(config['data_dir'])
    assert sha(data / 'COMPLETE.json') == config['data_complete_sha256']
    for name, record in read(data / 'COMPLETE.json')['files'].items():
        assert sha(contained(data, name)) == (record['sha256'] if isinstance(record, dict) else record), name


def submit(unit, config, manifest, row, save):
    admission = Path(manifest['submission_lock'])
    assert admission == Path('/ibex/project/c2014/linkgda-clmpt/embedpvp-matched-20261221/operations/submission.lock')
    with admission.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        live = call(['squeue', '--array', '-h', '-u', manifest['user'], '-o', '%i'])
        if len(live.splitlines()) >= manifest['maximum_user_jobs']:
            return
        admit_inputs(unit, config)
        assert shutil.disk_usage(Path(unit['output']).parent).free >= manifest['minimum_free_bytes'], 'Insufficient storage before submission'
        if manifest['site'] == 'orix':
            quota = call(['bash', '-lc', 'storage_usage'])
            clean = re.sub(r'\x1b\[[0-9;]*m', '', quota)
            match = re.search(r'/mnt/data/u/' + re.escape(manifest['user']) + r'\s+([0-9.]+)([KMGT]i)\s*/\s*([0-9.]+)([KMGT]i)', clean)
            assert match, 'Cannot verify Orix data quota before submission'
            factors = {'Ki': 1024, 'Mi': 1024**2, 'Gi': 1024**3, 'Ti': 1024**4}
            used = float(match[1]) * factors[match[2]]
            total = float(match[3]) * factors[match[4]]
            assert total - used >= manifest['minimum_free_bytes'], 'Insufficient reported Orix quota headroom'
            row['quota_checked_at'] = time.time()
        if row['allocations'] >= manifest['maximum_allocations']:
            row.update(status='ATTENTION', reason='Allocation bound reached')
            save()
            return
        name = unit['job_name']
        assert not call(['squeue', '--array', '-h', '-u', manifest['user'], '-n', name, '-o', '%i']), 'Duplicate job name'
        if row['allocations'] == 0:
            assert not Path(unit['output']).exists(), 'Fresh owned output required'
        root = Path(unit['output'] + '.launcher')
        root.mkdir(parents=True, exist_ok=True)
        row.update(status='SUBMITTING', submit_intent_at=time.time())
        save()
        args = ['sbatch', '--parsable', '--job-name=' + name, '--output=' + str(root / '%j.out'), '--error=' + str(root / '%j.err')]
        if manifest.get('account'):
            args.append('--account=' + manifest['account'])
        args.extend([unit['launcher'], unit['python'], unit['worker'], unit['config'], unit['output']])
        answer = call(args)
        assert re.fullmatch(r'[0-9]+(?:;[^\s]+)?', answer), answer
        row.update(status='ACTIVE', job=answer.split(';')[0], allocations=row['allocations'] + 1)
        row.setdefault('job_ids', []).append(row['job'])
        save()


def tick(manifest, state, save):
    for unit in manifest['units']:
        row = state['units'][unit['id']]
        config = validate(unit)
        if row['status'] in ('COMPLETE', 'ATTENTION'):
            continue
        if row.get('job'):
            job = row['job']
            queue = subprocess.run(['squeue', '--array', '-h', '-j', job, '-o', '%T'], capture_output=True, text=True, timeout=120)
            if queue.returncode and 'Invalid job id specified' not in queue.stderr:
                queue.check_returncode()
            if queue.stdout.strip():
                row['scheduler_state'] = queue.stdout.strip()
                continue
            accounting = subprocess.run(['sacct', '-X', '-nP', '-j', job, '-o', 'JobIDRaw,State,ExitCode'], capture_output=True, text=True, timeout=120)
            if accounting.returncode:
                row.setdefault('accounting_error_since', time.time())
                row['accounting_error'] = accounting.stderr
                assert time.time() - row['accounting_error_since'] < 3600, 'Accounting service unavailable for one hour; no retry submission'
                continue
            row.pop('accounting_error_since', None)
            row.pop('accounting_error', None)
            records = [line.split('|') for line in accounting.stdout.splitlines() if line.split('|')[0] == job]
            if not records:
                row.setdefault('accounting_missing_since', time.time())
                assert time.time() - row['accounting_missing_since'] < 600, 'No terminal accounting for600seconds'
                continue
            row.pop('accounting_missing_since', None)
            _, status, exitcode, *_ = records[0]
            row.update(scheduler_state=status, exitcode=exitcode)
            exitpath = Path(unit['output'] + '.launcher') / ('exit-' + job + '.txt')
            launcher_exit = exitpath.read_text().strip() if exitpath.is_file() else None
            if status == 'COMPLETED' and exitcode == '0:0' and launcher_exit == '0':
                complete = read(Path(unit['output']) / 'COMPLETE.json')
                value = progress(unit, config, -1)
                assert complete.get('steps', complete.get('step')) == value['step'] == config['maximum_steps']
                assert complete['identity_sha256'] == value['identity_sha256']
                for name, digest in complete['files'].items():
                    assert sha(contained(unit['output'], name)) == digest
                row.update(status='COMPLETE', complete_sha256=sha(Path(unit['output']) / 'COMPLETE.json'), independently_accepted=False)
                save()
                continue
            clean_pause = status == 'FAILED' and exitcode == '75:0' and launcher_exit == '75'
            interrupted = status in ('PREEMPTED', 'TIMEOUT')
            if not clean_pause and not interrupted:
                row.update(status='ATTENTION', reason='Scheduler failure, cancellation or unverified exit; no automatic retry')
                save()
                continue
            value = progress(unit, config, row['start_step'])
            if clean_pause:
                paused = read(Path(unit['output']) / 'PAUSED.json')
                assert paused['step'] == value['step'] and paused['reason'] in ('signal', 'deadline')
            else:
                assert not (Path(unit['output']) / 'ATTENTION.json').exists(), 'Worker error marker after interruption'
                row.setdefault('interruption_recoveries', []).append({'job': job, 'scheduler_state': status, 'durable_step': value['step'], 'checkpoint_sha256': value['checkpoint_sha256']})
            row.update(status='READY', start_step=value['step'], prior_job=job)
            row.pop('job')
            save()
        if row['status'] != 'READY':
            continue
        submit(unit, config, manifest, row, save)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--state', required=True)
    parser.add_argument('--go')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    manifest = read(args.manifest)
    digest = sha(args.manifest)
    assert manifest['campaign'] == 'embedpvp-matched-20261221' and manifest['site'] == 'ibex'
    assert 1 <= manifest['maximum_allocations'] <= 64
    assert 1 <= manifest['maximum_user_jobs'] <= (8 if manifest['site'] == 'orix' else 24)
    assert manifest['minimum_free_bytes'] >= 10 * 1024**3
    assert len(manifest['units']) == 1
    for unit in manifest['units']:
        validate(unit)
    if not args.execute:
        print(json.dumps({'launch': False, 'manifest_sha256': digest}))
        return
    go = read(args.go)
    assert go['authorized_execution'] is True and go['manifest_sha256'] == digest
    root = Path(args.state)
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    path = root / 'state.json'
    if path.exists():
        state = read(path)
        assert state['manifest_sha256'] == digest
        assert not any(row['status'] == 'SUBMITTING' for row in state['units'].values()), 'Ambiguous submission requires reconciliation'
    else:
        state = {'started_at': time.time(), 'manifest_sha256': digest, 'units': {unit['id']: {'status': 'READY', 'allocations': 0, 'start_step': 0} for unit in manifest['units']}}
    def save():
        state['updated_at'] = time.time()
        write(path, state)
    save()
    assert isinstance(state.get('started_at'), (int, float)), 'Missing persisted wallclock bound'
    for _ in range(30240):
        try:
            assert time.time() - state['started_at'] < 21 * 86400, 'Twenty-one-day controller wallclock bound'
            tick(manifest, state, save)
            save()
        except Exception as error:
            write(root / 'ATTENTION.json', {'time': time.time(), 'error': repr(error), 'manifest_sha256': digest})
            raise
        statuses = {row['status'] for row in state['units'].values()}
        if statuses <= {'COMPLETE', 'ATTENTION'}:
            write(root / ('DONE.json' if statuses == {'COMPLETE'} else 'ATTENTION.json'), state)
            return
        time.sleep(60)
    write(root / 'ATTENTION.json', {'reason': 'Twenty-one-day controller bound', 'state': state})


if __name__ == '__main__':
    main()
