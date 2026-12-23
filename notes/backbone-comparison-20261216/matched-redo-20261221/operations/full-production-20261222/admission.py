"""Hash and capacity admission before an owned backbone allocation."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8388608), b''):
            value.update(block)
    return value.hexdigest()


def check(manifest_path, expected, unit_id, gpu=False):
    assert sha(manifest_path) == expected
    manifest = json.loads(Path(manifest_path).read_text())
    assert manifest['test_access'] is False
    assert manifest['site'] == 'orix'
    matches = [unit for unit in manifest['units'] if unit['id'] == unit_id]
    assert len(matches) == 1
    unit = matches[0]
    assert sha(unit['config']) == unit['config_sha256']
    config = json.loads(Path(unit['config']).read_text())
    assert config['phase'] == 'pretrain' and config['test_access'] is False
    assert config['backbone']['name'] == unit_id
    assert config['seed'] == 0 and config['epochs'] == 250 and config['source_recipe_reviewed'] is True
    source = Path(unit['source']).resolve()
    commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True, timeout=30).strip()
    assert commit == unit['source_commit']
    for name, expected_sha in config['source_hashes'].items():
        path = (source / 'code' / name).resolve()
        assert path.is_relative_to(source / 'code') and sha(path) == expected_sha
    for item in unit['required_files']:
        assert sha(item['path']) == item['sha256']
    for key in ('launcher', 'admission'):
        assert sha(unit[key]) == unit[key + '_sha256']
    budget = manifest['storage_budget']
    assert budget['reservation_bytes'] >= manifest['storage_payload_bound_bytes']
    assert budget['quota_used_upper_bytes'] + budget['other_reservations_bytes'] + budget['reservation_bytes'] <= budget['quota_limit_bytes']
    assert budget['aggregate_verified'] is True
    directory = Path(unit['output']).parent
    while not directory.exists():
        directory = directory.parent
    free = shutil.disk_usage(directory).free
    assert free >= budget['reservation_bytes'] + budget['filesystem_safety_bytes'], (free, budget)
    assert Path(unit['output']).resolve().is_relative_to(Path(manifest['campaign']).resolve())
    if gpu:
        import torch
        import numpy
        assert numpy.__version__ == unit['numpy_version']
        assert torch.cuda.is_available()
        actual = {'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0)}
        assert actual == unit['runtime'], actual
    return {'unit': unit_id, 'config_sha256': unit['config_sha256'], 'manifest_sha256': expected, 'free_bytes': free, 'reserved_bytes': budget['reservation_bytes'], 'gpu_checked': gpu, 'status': 'READY'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--unit', required=True)
    parser.add_argument('--gpu-check', action='store_true')
    args = parser.parse_args()
    print(json.dumps(check(args.manifest, args.manifest_sha256, args.unit, args.gpu_check), sort_keys=True))


if __name__ == '__main__':
    main()
