"""Submit exactly one hash-authorized owned RESCAL signal qualification."""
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
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', required=True)
    parser.add_argument('--spec-sha256', required=True)
    parser.add_argument('--go', required=True)
    args = parser.parse_args()
    assert sha(args.spec) == args.spec_sha256
    spec = json.loads(Path(args.spec).read_text())
    go = json.loads(Path(args.go).read_text())
    assert go['authorized_qualification'] is True and go['spec_sha256'] == args.spec_sha256
    assert go['manifest_sha256'] == spec['manifest_sha256']
    assert sha(Path(__file__)) == spec['submitter_sha256']
    for key in ('launcher', 'driver'):
        assert sha(spec[key]) == spec[key + '_sha256']
    assert sha(spec['manifest']) == spec['manifest_sha256']
    manifest = json.loads(Path(spec['manifest']).read_text())
    unit = next(unit for unit in manifest['units'] if unit['id'] == 'rescal')
    subprocess.run([unit['python'], unit['admission'], '--manifest', spec['manifest'], '--manifest-sha256', spec['manifest_sha256'], '--unit', 'rescal'], check=True, timeout=120)
    receipts = Path(spec['output'] + '.launcher')
    receipts.mkdir(parents=True, exist_ok=True)
    lock = (receipts / 'submission.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert not (receipts / 'SUBMIT-INTENT.json').exists(), 'Existing or ambiguous submission: reconcile; never resubmit automatically'
    assert not Path(spec['output']).exists()
    site_lock = Path('/mnt/data/u/zhapacfp/link-gda/.orix-user-submission.lock').open('a')
    with site_lock:
        fcntl.flock(site_lock, fcntl.LOCK_EX)
        live = subprocess.check_output(['squeue', '--array', '-h', '-u', manifest['user'], '-o', '%i'], text=True, timeout=30).splitlines()
        assert len(live) < manifest['maximum_user_jobs']
        name = spec['job_name']
        assert not subprocess.check_output(['squeue', '--array', '-h', '-u', manifest['user'], '-n', name, '-o', '%i'], text=True, timeout=30).strip()
        write(receipts / 'SUBMIT-INTENT.json', {'spec_sha256': args.spec_sha256, 'time': time.time(), 'job_name': name})
        command = ['sbatch', '--parsable', '--account=' + manifest['account'], '--job-name=' + name,
                   '--output=' + str(receipts / '%j.out'), '--error=' + str(receipts / '%j.err'),
                   spec['launcher'], spec['python'], unit['admission'], spec['manifest'], spec['manifest_sha256'],
                   args.spec, args.spec_sha256, spec['driver'], spec['output']]
        answer = subprocess.check_output(command, text=True, timeout=120).strip()
        assert re.fullmatch(r'[0-9]+(?:;[^\s]+)?', answer)
        write(receipts / 'SUBMITTED.json', {'job_id': answer.split(';')[0], 'spec_sha256': args.spec_sha256, 'manifest_sha256': spec['manifest_sha256'], 'time': time.time(), 'command': command})
        print(answer)


if __name__ == '__main__':
    main()
