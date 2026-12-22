"""One same-GPU 200-update query resume qualification, with retained pause checkpoint."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import torch


def sha(path):
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8388608), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    assert config['purpose'] == 'qualification' and config['maximum_steps'] == 200 and config['evaluation_every_updates'] == 200
    assert not args.output.exists()
    args.output.mkdir(parents=True)
    assert shutil.disk_usage(args.output).free >= 24 * 1024**3
    deadline = time.time() + 9000
    calls = []
    def call(name, pause=None):
        command = [sys.executable, '-u', str(args.worker), '--config', str(args.config), '--output', str(args.output / name)]
        if pause is not None:
            command += ['--pause-at-step', str(pause)]
        with (args.output / (name + '-' + str(pause) + '.log')).open('w') as stream:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=max(1, min(6600, deadline - time.time())))
        calls.append({'name': name, 'pause': pause, 'returncode': result.returncode})
        assert result.returncode == (75 if pause else 0), calls[-1]
    call('uninterrupted')
    call('resumed', 11)
    paused_root = args.output / 'resumed'
    paused = json.loads((paused_root / 'PAUSED.json').read_text())
    progress = json.loads((paused_root / 'progress.json').read_text())
    assert paused['step'] == progress['step'] == 11 and paused['reason'] == 'qualification_pause'
    pause_checkpoint = (paused_root / progress['checkpoint']).resolve()
    assert pause_checkpoint.is_relative_to(paused_root.resolve()) and sha(pause_checkpoint) == progress['checkpoint_sha256']
    preserved = args.output / 'pause-evidence'
    preserved.mkdir()
    shutil.copy2(pause_checkpoint, preserved / 'step11-full.pt')
    assert sha(preserved / 'step11-full.pt') == progress['checkpoint_sha256']
    shutil.copy2(paused_root / 'progress.json', preserved / 'progress.json')
    shutil.copy2(paused_root / 'PAUSED.json', preserved / 'PAUSED.json')
    call('resumed')
    module_spec = importlib.util.spec_from_file_location('qualification_compare', args.worker.parent / 'state_compare.py')
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    states, curves, selections = [], [], []
    retained = {}
    for name in ('uninterrupted', 'resumed'):
        directory = args.output / name
        complete = json.loads((directory / 'COMPLETE.json').read_text())
        progress = json.loads((directory / 'progress.json').read_text())
        assert complete['steps'] == progress['step'] == 200
        for filename, digest in complete['files'].items():
            assert sha(directory / filename) == digest, filename
        state = torch.load(directory / progress['checkpoint'], map_location='cpu', weights_only=False)
        states.append({key: state[key] for key in ('step', 'position', 'model', 'optimizer', 'sampler', 'python_rng', 'numpy_rng', 'torch_rng', 'cuda_rng', 'pending_evaluation')})
        curves.append(json.loads((directory / 'curve.json').read_text()))
        selections.append(json.loads((directory / 'selection.json').read_text()))
        retained[name] = {'complete_sha256': sha(directory / 'COMPLETE.json'), 'checkpoint': progress['checkpoint'], 'checkpoint_sha256': progress['checkpoint_sha256']}
    comparison = module.compare(*states)
    assert comparison['exact'] is True
    assert [row['step'] for row in curves[0]] == [0, 200] == [row['step'] for row in curves[1]]
    assert selections[0] == selections[1]
    for left, right in zip(curves[0], curves[1]):
        assert left['validation'] == right['validation']
        with np.load(left['scores'], allow_pickle=False) as a, np.load(right['scores'], allow_pickle=False) as b:
            assert set(a.files) == set(b.files)
            assert all(np.array_equal(a[key], b[key]) for key in a.files)
    logs = [[json.loads(line) for line in (args.output / name / 'updates.jsonl').read_text().splitlines()] for name in ('uninterrupted', 'resumed')]
    assert len(logs[0]) == len(logs[1]) == 200
    for left, right in zip(*logs):
        assert {key: value for key, value in left.items() if key != 'update_seconds'} == {key: value for key, value in right.items() if key != 'update_seconds'}
    proofs = list(paused_root.glob('restore-proof-*.json'))
    assert proofs and all(json.loads(path.read_text())['actual_restored_state']['exact'] is True for path in proofs)
    receipt = {'passed': True, 'qualification_only': True, 'independent_review_required': True, 'config_sha256': sha(args.config), 'worker_sha256': sha(args.worker), 'calls': calls, 'pause_step': 11, 'terminal_steps': 200, 'pause_checkpoint_sha256': sha(preserved / 'step11-full.pt'), 'retained_pause_checkpoint': str(preserved / 'step11-full.pt'), 'terminal_state_comparison': comparison, 'scores_and_panels_exact': True, 'separate_head_selection_exact': True, '200_loss_sampler_receipts_exact': True, 'terminal_artifacts': retained, 'test_access': False, 'scheduler_TERM_qualified': False}
    temporary = args.output / 'QUERY-QUALIFICATION.json.tmp'
    temporary.write_text(json.dumps(receipt, indent=2) + '\n')
    os.replace(temporary, args.output / 'QUERY-QUALIFICATION.json')


if __name__ == '__main__':
    main()
