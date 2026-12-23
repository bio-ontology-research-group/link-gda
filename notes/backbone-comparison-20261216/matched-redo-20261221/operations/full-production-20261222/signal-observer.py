"""Read-only qualification observer using exact-session durable wake transport."""
import importlib.util
import json
from pathlib import Path
import shlex
import hashlib


assert hashlib.sha256(Path(__file__).with_name('observer.py').read_bytes()).hexdigest() == 'a09e99607cc2d46a711990cb0ce4518c4dcd7de0d6694f1928233906637bb97f'
spec = importlib.util.spec_from_file_location('campaign_observer', Path(__file__).with_name('observer.py'))
observer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(observer)


def probe(directory, manifest_hash):
    program = r'''import hashlib,json,subprocess,time
from pathlib import Path
root=Path(DIRECTORY)
manifest=root/'observer-manifest.json'
assert hashlib.sha256(manifest.read_bytes()).hexdigest()==DIGEST
spec=json.loads(manifest.read_text());job=spec['job_id'];assert job.isdigit()
state={'manifest_sha256':DIGEST,'updated_at':time.time(),'units':{}}
result={'exists':True,'observed_at':time.time(),'state':state}
records=[r.split('|') for r in subprocess.check_output(['sacct','-X','-nP','-j',job,'-o','JobIDRaw,State,ExitCode'],text=True).splitlines() if r.split('|')[0]==job]
row={'status':'ACTIVE','job_ids':[job]}
if records:
 _,status,exitcode,*_=records[0]
 row.update(scheduler_state=status,exitcode=exitcode)
 if status not in ('PENDING','RUNNING','CONFIGURING','COMPLETING','REQUEUED','RESIZING','SUSPENDED'):
  path=Path(spec['output']+'.launcher')/'SIGNAL-QUALIFICATION.json'
  if status=='COMPLETED' and exitcode=='0:0' and path.is_file():
   value=json.loads(path.read_text())
   assert value['qualification_only'] is True and value['scheduler_TERM_delivered'] is True and value['full_state_exact'] is True and value['rng_exact'] is True
   assert value['passed'] is True and value['job_id']==job and value['spec_sha256']==spec['qualification_spec_sha256']
   assert value['terminal_step']==value['paused_step']+10
   exitpath=Path(spec['output']+'.launcher')/('exit-'+job+'.txt')
   assert exitpath.read_text().strip()=='0'
   digest=hashlib.sha256(path.read_bytes()).hexdigest()
   row.update(status='COMPLETE',complete_sha256=digest,independently_accepted=False)
   result['DONE.json']={'sha256':digest,'value':value}
  else:
   row.update(status='ATTENTION',reason='Qualification terminal without expected exact-state proof; no retry')
   result['ATTENTION.json']={'value':row}
state['units']['rescal-scheduler-term']=row
result['state_sha256']=hashlib.sha256(json.dumps(state,sort_keys=True).encode()).hexdigest()
print(json.dumps(result))
'''.replace('DIRECTORY', repr(directory)).replace('DIGEST', repr(manifest_hash))
    return json.loads(observer.call([observer.ORIX, 'python3 -c ' + shlex.quote(program)]))


if __name__ == '__main__':
    observer.remote_probe = probe
    observer.main()
