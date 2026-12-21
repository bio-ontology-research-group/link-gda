"""Read-only Orix controller observer with exact-session, at-most-once event delivery."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import time


CC = '/home/zhapacfp/.local/bin/ccmux'
ORIX = '/home/zhapacfp/.local/bin/orixlogin'


def dump(path, value):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def call(args):
    return subprocess.run(args, capture_output=True, text=True, check=True, timeout=120).stdout


def exact_target(binding):
    targets = json.loads(call([CC, 'show', '--json']))
    matches = [entry for entry in targets if entry.get('id') == binding['id']]
    if len(matches) != 1:
        raise RuntimeError('Root identity missing or duplicated; no wake')
    target = matches[0]
    for key in ('nativeSessionId', 'cwd', 'tmuxPane', 'pid'):
        if target.get(key) != binding[key]:
            raise RuntimeError('Root identity mismatch in ' + key + '; no wake')
    return target.get('status')


def remote_probe(directory, manifest_hash):
    program = r'''import hashlib,json,subprocess,time
from pathlib import Path
root=Path(DIRECTORY)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(8388608),b''):h.update(block)
 return h.hexdigest()
manifest_path=root/'manifest.json'
assert sha(manifest_path)==MANIFEST_HASH
manifest=json.loads(manifest_path.read_text())
state={'manifest_sha256':MANIFEST_HASH,'updated_at':time.time(),'units':{}}
for unit in manifest['units']:
 assert sha(Path(unit['spec']))==unit['spec_sha256']
 spec=json.loads(Path(unit['spec']).read_text())
 job=unit['job_id'];assert job.isdigit()
 result=subprocess.run(['sacct','-X','-nP','-j',job,'-o','JobIDRaw,State,ExitCode'],capture_output=True,text=True,check=True)
 records=[line.split('|') for line in result.stdout.splitlines() if line.split('|')[0]==job]
 row={'status':'ACTIVE','job_ids':[job]}
 if records:
  _,status,exitcode,*_=records[0]
  row.update(scheduler_state=status,exitcode=exitcode)
  if status not in ('PENDING','RUNNING','CONFIGURING','COMPLETING','REQUEUED','RESIZING','SUSPENDED'):
   output=Path(spec['output']);exitpath=Path(spec['output']+'.launcher')/('exit-'+job+'.txt')
   if status=='FAILED' and exitcode=='75:0' and exitpath.exists() and exitpath.read_text().strip()=='75':
    progress=json.loads((output/'progress.json').read_text());paused=json.loads((output/'PAUSED.json').read_text())
    checkpoint=(output/progress['checkpoint']).resolve();assert checkpoint.is_relative_to(output.resolve())
    assert sha(checkpoint)==progress['checkpoint_sha256']
    assert progress['step']==paused['step']==spec['pause_at_step'] and paused['reason']=='intentional_pause'
    receipt=json.loads((Path(spec['output']+'.launcher')/('qualification-'+job+'.json')).read_text())
    assert receipt['spec_sha256']==unit['spec_sha256'] and receipt['returncode']==75
    if len(spec['qualification_stop_steps'])==2:assert receipt['mid_epoch_continuation_verified'] is True
    row.update(status='COMPLETE',complete_sha256=sha(output/'progress.json'),qualification_only=True)
   else:row.update(status='ATTENTION',reason='Unexpected qualification terminal state; no retry')
 state['units'][unit['id']]=row
result={'exists':True,'observed_at':time.time(),'state':state,'state_sha256':hashlib.sha256(json.dumps(state,sort_keys=True).encode()).hexdigest()}
if all(row['status'] in ('COMPLETE','ATTENTION') for row in state['units'].values()):
 key='ATTENTION.json' if any(row['status']=='ATTENTION' for row in state['units'].values()) else 'DONE.json'
 result[key]={'sha256':result['state_sha256'],'value':{'qualification_only':True,'independent_review_required':True}}
print(json.dumps(result))
'''
    program = program.replace('DIRECTORY', repr(directory)).replace('MANIFEST_HASH', repr(manifest_hash))
    return json.loads(call([ORIX, 'python3 -c ' + shlex.quote(program)]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--remote-state', required=True)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--state', required=True)
    parser.add_argument('--binding', required=True)
    args = parser.parse_args()
    assert re.fullmatch('[a-f0-9]{64}', args.manifest_sha256)
    assert args.remote_state.startswith('/mnt/data/u/zhapacfp/link-gda/')
    binding = json.loads(Path(args.binding).read_text())
    exact_target(binding)
    root = Path(args.state)
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    identity = {'remote_state': args.remote_state, 'manifest_sha256': args.manifest_sha256, 'binding': binding}
    if (root / 'identity.json').exists():
        assert json.loads((root / 'identity.json').read_text()) == identity
    else:
        dump(root / 'identity.json', identity)
    events = root / 'events'
    events.mkdir(exist_ok=True)
    consecutive_errors = 0
    started = time.time()
    for iteration in range(10080):
        try:
            observation = remote_probe(args.remote_state, args.manifest_sha256)
            dump(root / 'heartbeat.json', {'iteration': iteration, 'observation': observation})
            consecutive_errors = 0
            pending = {}
            state = observation.get('state', {})
            terminal_now = 'DONE.json' in observation or 'ATTENTION.json' in observation
            if not terminal_now and time.time() - state.get('updated_at', started) > 900:
                pending['controller:stale'] = {'kind': 'controller_stale', 'updated_at': state.get('updated_at'), 'seconds': time.time() - state.get('updated_at', started)}
            if not state and time.time() - started > 900:
                pending['controller:missing-state'] = {'kind': 'controller_missing_state', 'seconds_since_observer_start': time.time() - started}
            for name, unit in state.get('units', {}).items():
                if unit['status'] == 'COMPLETE':
                    pending['unit:' + name] = {'kind': 'unit_complete', 'unit': name, 'receipt_sha256': unit.get('complete_sha256'), 'job_ids': unit.get('job_ids', [])}
                elif unit['status'] == 'ATTENTION':
                    pending['attention:' + name] = {'kind': 'unit_attention', 'unit': name, 'state': unit}
            for name in ('DONE.json', 'ATTENTION.json'):
                if name in observation:
                    pending['controller:' + name] = {'kind': 'controller_terminal', 'file': name, 'receipt': observation[name]}
            for key, detail in pending.items():
                event_id = hashlib.sha256((args.manifest_sha256 + ':' + key).encode()).hexdigest()[:24]
                event = events / event_id
                event.mkdir(exist_ok=True)
                if (event / 'send-intent.json').exists():
                    if not (event / 'send-result.json').exists():
                        dump(root / 'DELIVERY-ATTENTION.json', {'event': event_id, 'reason': 'send intent exists without result; no automatic retry'})
                    continue
                dump(event / 'pending.json', {'event_id': event_id, 'event_key': key, 'manifest_sha256': args.manifest_sha256, 'detail': detail, 'observation': observation})
                if exact_target(binding) != 'idle':
                    continue
                time.sleep(1)
                if exact_target(binding) != 'idle':
                    continue
                message = ('Authorized corrected five-backbone H100 runtime qualification observation: ' + key + '. Read ' + str(event / 'pending.json') +
                           '. Exact manifest SHA256 ' + args.manifest_sha256 + '. Independently review completion or diagnose attention. '
                           'No scientific acceptance or TEST access is implied. Full production remains gated on independent qualification review; '
                           'preserve unrelated jobs and data.')
                dump(event / 'send-intent.json', {'time': time.time(), 'message': message, 'binding': binding})
                result = subprocess.run([CC, 'send', binding['id'], message], capture_output=True, text=True, timeout=120)
                dump(event / 'send-result.json', {'time': time.time(), 'returncode': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr})
                if result.returncode:
                    dump(root / 'DELIVERY-ATTENTION.json', {'event': event_id, 'reason': 'send failed; no automatic retry'})
                break
            terminal = 'DONE.json' in observation or 'ATTENTION.json' in observation
            all_attempted = all((events / hashlib.sha256((args.manifest_sha256 + ':' + key).encode()).hexdigest()[:24] / 'send-intent.json').exists() for key in pending)
            if terminal and all_attempted:
                dump(root / 'STOPPED.json', {'time': time.time(), 'reason': 'all observed terminal events attempted once', 'observation': observation})
                return
        except (subprocess.SubprocessError, ValueError, RuntimeError, AssertionError, OSError) as error:
            consecutive_errors += 1
            with (root / 'errors.jsonl').open('a') as stream:
                stream.write(json.dumps({'time': time.time(), 'error': repr(error), 'consecutive_errors': consecutive_errors}) + '\n')
            if isinstance(error, (RuntimeError, AssertionError)) or consecutive_errors >= 5:
                dump(root / 'OBSERVER-ATTENTION.json', {'time': time.time(), 'error': repr(error), 'consecutive_errors': consecutive_errors})
                return
        time.sleep(60)
    dump(root / 'BOUND-REACHED.json', {'time': time.time(), 'iterations': 10080})


if __name__ == '__main__':
    main()
