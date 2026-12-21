"""Narrow exact-commit Orix source delivery; never submit or modify existing runs."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time


SOURCE = '/home/zhapacfp/Git/link-gda-backbones-source-recipes-20261221'
OLD = '/home/zhapacfp/Git/link-gda-backbones-20261220'
CAMPAIGN = '/mnt/data/u/zhapacfp/link-gda/runs/backbone-source-recipes-20261221-v1'
ORIX = '/home/zhapacfp/.local/bin/orixlogin'


def remote(program):
    result = subprocess.run([ORIX, 'python3 -c ' + shlex.quote(program)], capture_output=True, text=True, timeout=300)
    if result.returncode:
        raise RuntimeError(result.stderr + result.stdout)
    return result.stdout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--commit', required=True)
    parser.add_argument('--pins', required=True)
    parser.add_argument('--execute-stage', action='store_true')
    args = parser.parse_args()
    assert len(args.commit) == 40 and all(x in '0123456789abcdef' for x in args.commit)
    pins = json.loads(Path(args.pins).read_text())
    repo = Path(__file__).resolve().parents[4]
    assert (repo / 'code/kg_backbone_pilot/run.py').is_file()
    for name, digest in pins.items():
        assert hashlib.sha256((repo / 'code' / name).read_bytes()).hexdigest() == digest
    if not args.execute_stage:
        print(json.dumps({'execute': False, 'source': SOURCE, 'campaign': CAMPAIGN, 'commit': args.commit}))
        return
    program = "import pathlib,subprocess,json\n"
    program += 'destination=pathlib.Path(' + repr(SOURCE) + ')\n'
    program += 'assert not destination.exists(), "Isolated source already exists; reconcile rather than overwrite"\n'
    program += 'url=subprocess.check_output(["git","-C",' + repr(OLD) + ',"remote","get-url","origin"],text=True).strip()\n'
    program += 'subprocess.run(["git","clone","--no-checkout",url,str(destination)],check=True,capture_output=True)\n'
    program += 'subprocess.run(["git","-C",str(destination),"checkout","--detach",' + repr(args.commit) + '],check=True,capture_output=True)\n'
    program += 'assert subprocess.check_output(["git","-C",str(destination),"rev-parse","HEAD"],text=True).strip()==' + repr(args.commit) + '\n'
    program += 'print(json.dumps({"source":str(destination),"commit":' + repr(args.commit) + '}))\n'
    checkout = json.loads(remote(program))
    delivered = []
    paths = [(repo / 'code' / name, SOURCE + '/code/' + name) for name in pins if '/references/official-' in name]
    paths += [(Path(__file__).parent / name, CAMPAIGN + '/operations/' + name) for name in ('qualification-driver.py', 'qualification-preflight.py', 'orix-qualification.sh')]
    protocol = repo / 'notes/experiment-roadmap-20261123/execution/completion-20261124/production/prod/protocols/suite-query-v2.json'
    paths.append((protocol, CAMPAIGN + '/protocols/suite-query-v2.json'))
    for local, destination in paths:
        raw = local.read_bytes(); digest = hashlib.sha256(raw).hexdigest()
        program = 'import base64,hashlib,pathlib,json\np=pathlib.Path(' + repr(destination) + ')\n'
        program += 'data=base64.b64decode(' + repr(base64.b64encode(raw).decode()) + ')\n'
        program += 'assert hashlib.sha256(data).hexdigest()==' + repr(digest) + '\n'
        program += 'p.parent.mkdir(parents=True,exist_ok=True)\nassert not p.exists(), "Delivery target exists"\np.write_bytes(data)\n'
        program += 'assert hashlib.sha256(p.read_bytes()).hexdigest()==' + repr(digest) + '\nprint(json.dumps({"path":str(p),"sha256":' + repr(digest) + '}))\n'
        delivered.append(json.loads(remote(program)))
    program = 'import pathlib,hashlib,json\nroot=pathlib.Path(' + repr(SOURCE + '/code') + ')\npins=' + repr(pins) + '\n'
    program += 'for name,digest in pins.items():\n assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name\nprint(json.dumps({"verified_source_files":len(pins)}))\n'
    verification = json.loads(remote(program))
    receipt = {'recorded_at': time.time(), 'checkout': checkout, 'deliveries': delivered, 'source_verification': verification, 'submitted': False}
    output = Path(__file__).parent / 'QUALIFICATION-STAGING-RECEIPT.json'
    assert not output.exists()
    output.write_text(json.dumps(receipt, indent=2) + '\n')
    print(output)


if __name__ == '__main__':
    main()
