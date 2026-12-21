"""Small same-GPU suite-worker continuation qualification, no scientific result."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--python', required=True)
    parser.add_argument('--worker', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    root = Path(args.output)
    assert not root.exists(), 'Preserve existing qualification'
    root.mkdir(parents=True)
    config = json.loads(Path(args.config).read_text())
    assert config['purpose'] == 'qualification' and config['maximum_steps'] == 200
    def run(name, pause=None):
        command = [args.python, '-u', args.worker, '--config', args.config, '--output', str(root / name)]
        if pause is not None:
            command.extend(['--pause-at-step', str(pause)])
        with (root / (name + '-' + str(pause) + '.log')).open('w') as stream:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=6600)
        assert result.returncode == (75 if pause else 0), result.returncode
    run('uninterrupted')
    run('resumed', 11)
    paused = json.loads((root / 'resumed/PAUSED.json').read_text())
    assert paused['reason'] == 'qualification_pause' and paused['step'] == 11
    run('resumed')
    import torch
    spec = importlib.util.spec_from_file_location('independent_compare', Path(args.worker).parent / 'state_compare.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    states = []
    for name in ('uninterrupted', 'resumed'):
        progress = json.loads((root / name / 'progress.json').read_text())
        assert progress['step'] == 200
        value = torch.load(root / name / progress['checkpoint'], map_location='cpu', weights_only=False)
        for key in ('log_bytes', 'log_sha256'):
            value.pop(key)
        states.append(value)
    comparison = module.compare(*states)
    assert comparison['exact'] is True, comparison
    assert list((root / 'resumed').glob('restore-proof-*.json'))
    result = {'qualification_only': True, 'independent_review_required': True, 'time': time.time(),
              'pause_step': 11, 'terminal_step': 200, 'exact_state_comparison': comparison,
              'log_byte_metadata_excluded': ['log_bytes', 'log_sha256'],
              'signal_forwarding_qualified': False, 'reason': 'Intentional mid-epoch continuation proof; scheduler signal proof separate'}
    (root / 'QUALIFICATION.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
