"""Verify a frozen source-specific pretraining qualification without submitting jobs."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', required=True)
    parser.add_argument('--spec-sha256', required=True)
    parser.add_argument('--gpu-check', action='store_true')
    args = parser.parse_args()
    assert sha(args.spec) == args.spec_sha256
    spec = json.loads(Path(args.spec).read_text())
    assert spec['purpose'] == 'source-specific-runtime-qualification'
    assert spec['test_access'] is False and spec['scientific_source_reviewed'] is True
    source = Path(spec['source']).resolve()
    commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    assert commit == spec['commit']
    assert sha(spec['config']) == spec['config_sha256']
    config = json.loads(Path(spec['config']).read_text())
    assert config['recipe_reviewed'] is True and config['source_recipe_reviewed'] is True
    assert config['phase'] == 'pretrain' and config['test_access'] is False
    assert config['seed'] == 0 and config['epochs'] == 250
    assert config['canonical_source_rows'] is True
    assert config['source_graph_triples'] == 4222290 and config['training_triples'] == 2111145
    assert config['directional_queries_per_row'] == 2
    assert config['input_row_presentations'] == 527786250 and config['positive_presentations'] == 1055572500
    assert config['maximum_steps'] == 250 * math.ceil(2111145 / config['batch_size'])
    assert config['checkpoint_every'] == 10 * math.ceil(2111145 / config['batch_size'])
    assert config['comparison_design'] == 'lmpnn-source-recipes-equal-positive-exposure-v1'
    assert config['scope'] == {'cohort': 'main', 'modality': 'PFS', 'fold': 0, 'taxonomy_mode': 'original'}
    assert config['backbone']['name'] in ('rescal', 'transe', 'distmult', 'conve', 'rotate')
    assert 1 <= spec['pause_at_step'] < config['maximum_steps']
    assert not Path(spec['output']).exists()
    assert Path(spec['output']).resolve().is_relative_to(Path(spec['campaign']).resolve())
    for relative, expected in config['source_hashes'].items():
        path = (source / 'code' / relative).resolve()
        assert path.is_relative_to(source / 'code') and sha(path) == expected
    for item in spec['required_files']:
        assert sha(item['path']) == item['sha256']
    if args.gpu_check:
        import numpy
        import torch
        assert torch.cuda.is_available()
        runtime = {'torch': torch.__version__, 'cuda': torch.version.cuda, 'numpy': numpy.__version__, 'gpu': torch.cuda.get_device_name(0)}
        assert runtime == spec['runtime'], runtime
    print(json.dumps({'status': 'READY', 'commit': commit, 'spec_sha256': args.spec_sha256, 'config_sha256': spec['config_sha256'], 'gpu_checked': args.gpu_check}))


if __name__ == '__main__':
    main()
