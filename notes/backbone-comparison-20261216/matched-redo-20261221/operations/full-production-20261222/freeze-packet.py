"""Bind reviewed operational bytes and aggregate capacity evidence; never submit."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resources', required=True, type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / 'manifest.json').read_text())
    resources = json.loads(args.resources.read_text())
    assert resources['aggregate_verified'] is True
    assert resources['reservation_bytes'] == int(2.5 * 1024**4)
    assert resources['quota_used_upper_bytes'] + resources['other_reservations_bytes'] + resources['reservation_bytes'] <= resources['quota_limit_bytes']
    campaign = '/mnt/data/u/zhapacfp/link-gda/runs/backbone-source-recipes-20261221-v1'
    remote = campaign + '/production-release-20261222'
    manifest['campaign'] = campaign
    manifest['storage_budget'] = resources
    manifest['storage_payload_bound_bytes'] = json.loads((root / 'STORAGE-BOUND.json').read_text())['pretrain_total_bytes']
    manifest['resource_evidence_sha256'] = sha(args.resources)
    manifest['controller_sha256'] = sha(root / 'controller.py')
    manifest['planning_only'] = True
    manifest['authorized_execution'] = False
    for unit in manifest['units']:
        unit['numpy_version'] = '1.26.4'
        unit['launcher'] = remote + '/orix-pretrain.sh'
        unit['launcher_sha256'] = sha(root / 'orix-pretrain.sh')
        unit['admission'] = remote + '/admission.py'
        unit['admission_sha256'] = sha(root / 'admission.py')
        config = root / unit['id'] / 'pretrain.json'
        assert sha(config) == unit['config_sha256']
    write(root / 'admission-manifest.json', manifest)
    rescal = next(unit for unit in manifest['units'] if unit['id'] == 'rescal')
    spec = {'qualification_only': True, 'test_access': False, 'purpose': 'corrected-backbone-worker-RESCAL-scheduler-TERM-resume',
            'manifest': remote + '/admission-manifest.json', 'manifest_sha256': sha(root / 'admission-manifest.json'),
            'source': rescal['source'], 'python': rescal['python'], 'config': rescal['config'], 'config_sha256': rescal['config_sha256'],
            'output': campaign + '/signal-qualification-20261222/rescal/run', 'job_name': 'kgsrc-rescal-term-s0',
            'launcher': remote + '/orix-signal-qualification.sh', 'launcher_sha256': sha(root / 'orix-signal-qualification.sh'),
            'driver': remote + '/signal-qualification.py', 'driver_sha256': sha(root / 'signal-qualification.py'),
            'submitter_sha256': sha(root / 'submit-signal.py')}
    write(root / 'signal-spec.json', spec)
    files = ['admission.py', 'controller.py', 'orix-pretrain.sh', 'orix-signal-qualification.sh', 'signal-qualification.py', 'submit-signal.py', 'bind-production.py', 'freeze-packet.py', 'observer.py', 'signal-observer.py', 'admission-manifest.json', 'signal-spec.json']
    packet = {'qualification_spec_sha256': sha(root / 'signal-spec.json'), 'admission_manifest_sha256': spec['manifest_sha256'],
              'files': {name: sha(root / name) for name in files}, 'config_sha256': {unit['id']: unit['config_sha256'] for unit in manifest['units']},
              'root_GO_required': True, 'signal_submit_command': [rescal['python'], remote + '/submit-signal.py', '--spec', remote + '/signal-spec.json', '--spec-sha256', sha(root / 'signal-spec.json'), '--go', remote + '/SIGNAL-GO.json'],
              'production_manifest_after_signal': 'Set planning_only=false, authorized_execution=true, signal_qualification_accepted=true, receipt path/SHA; independently review then rootGO exact new digest. No config edits.'}
    write(root / 'SUBMISSION-PACKET.json', packet)
    print(json.dumps(packet, indent=2))


if __name__ == '__main__':
    main()
