"""Protected synthetic actual-driver continuation with the dedicated order stream."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
import torch
from make_configs import sources
from run import sha
from state_compare import compare


def main(output):
    root = Path(tempfile.mkdtemp(prefix='kg-backbone-driver-check-source-'))
    graph = root / 'graph'
    graph.mkdir()
    (graph / 'SYNTHETIC_ONLY').touch()
    triples = np.array([[i % 43, (i % 2) * 2, (i + 1) % 43] for i in range(37)], dtype=np.int64)
    reciprocal = triples[:, [2, 1, 0]].copy()
    reciprocal[:, 1] += 1
    np.save(graph / 'triples.npy', np.concatenate((triples, reciprocal)))
    vocabulary = graph / 'vocabulary.json'
    vocabulary.write_text(json.dumps({'relations': {'r': 0, 'inverse:r': 1, 's': 2, 'inverse:s': 3}}))
    (graph / 'COMPLETE.json').write_text(json.dumps({'files': {'triples.npy': sha(graph / 'triples.npy'), 'vocabulary.json': sha(vocabulary)}}))
    protocol = root / 'protocol.json'
    protocol.write_text(json.dumps({'status': 'FROZEN', 'test_access': False}))
    config = {'format': 'kg-backbone-pilot-v1', 'recipe_reviewed': True, 'source_recipe_reviewed': True, 'test_access': False,
              'comparison_design': 'lmpnn-source-recipes-equal-positive-exposure-v1', 'purpose': 'synthetic-control-continuation',
              'seed': 0, 'scope': {'cohort': 'main', 'modality': 'PFS', 'fold': 0, 'taxonomy_mode': 'original'},
              'backbone': {'name': 'transe', 'entities': 43, 'relations': 4, 'width': 800, 'inverse_ids': [1, 0, 3, 2], 'margin': 0., 'distance_p': 2},
              'source_hashes': sources(), 'device': 'cpu', 'synthetic_cpu_check': True, 'phase': 'pretrain', 'maximum_steps': 2,
              'evaluation_every': 1, 'maximum_seconds': 240, 'checkpoint_every': 1000, 'training_triples': 37, 'source_graph_triples': 74, 'canonical_source_rows': True, 'source_forward_relation_ids': [0, 2],
              'graph_dir': str(graph), 'graph_complete_sha256': sha(graph / 'COMPLETE.json'),
              'frozen_query_protocol': {'path': str(protocol), 'sha256': sha(protocol)}, 'batch_size': 128,
              'objective': 'source-negative-sampling', 'optimizer': 'Adam', 'learning_rate': .0003, 'regularizer': 'none',
              'regularization_weight': 0., 'source_reciprocal': True, 'negative_samples': [3, 0, 4], 'negative_score_chunk': 16,
              'sampled_loss': 'kl', 'loss_offset': 0., 'common_data_order': 'original-complex-post-constructor-seed0',
              'sampling': {'distribution': 'uniform', 'replacement': True, 'filtered': False, 'shared': False}}
    path = root / 'config.json'
    path.write_text(json.dumps(config))
    environment = {**os.environ, 'PYTHONHASHSEED': '0', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
    command = [sys.executable, str(Path(__file__).with_name('run.py')), '--config', str(path)]
    for name, pause, expected in [('full', None, 0), ('resume', 1, 75), ('resume', None, 0)]:
        args = command + ['--output', str(root / name)] + (['--pause-at-step', str(pause)] if pause is not None else [])
        result = subprocess.run(args, env=environment, capture_output=True, text=True)
        assert result.returncode == expected, result.stderr
    states = []
    for name in ('full', 'resume'):
        directory = root / name
        progress = json.loads((directory / 'progress.json').read_text())
        assert sha(directory / progress['checkpoint']) == progress['checkpoint_sha256']
        states.append(torch.load(directory / progress['checkpoint'], map_location='cpu', weights_only=False))
    keys = ('model', 'optimizer', 'rng', 'data_order_rng', 'sampler', 'order', 'position', 'step')
    proof = compare({key: states[0][key] for key in keys}, {key: states[1][key] for key in keys})
    assert proof['exact']
    result = {'synthetic_cpu_only': True, 'actual_driver_full_pause_resume': True, 'data_order_rng_saved_and_restored': True,
              'full_state_exact': proof, 'temporary_artifacts': str(root), 'test_access': False}
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output)
