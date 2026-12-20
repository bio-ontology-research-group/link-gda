"""Prepare five fixed source-informed PFS pilot configs without new inputs."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from source_recipes import recipes
from make_configs import sources


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--query-protocol', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--pretrain-steps', type=int, default=10000)
    parser.add_argument('--query-steps', type=int, default=2500)
    parser.add_argument('--evaluation-every', type=int, default=500)
    parser.add_argument('--maximum-seconds', type=int, default=9000)
    parser.add_argument('--checkpoint-every', type=int, default=5000)
    args = parser.parse_args()
    assert not args.output.exists()
    recipe_path = args.output.with_name(args.output.name + '-recipes.json')
    recipe_path.write_text(json.dumps(recipes(), indent=2) + '\n')
    subprocess.run([sys.executable, str(Path(__file__).with_name('make_configs.py')), '--inputs', str(args.inputs), '--query-protocol', str(args.query_protocol),
                    '--output', str(args.output), '--run-root', str(args.run_root), '--pretrain-steps', str(args.pretrain_steps), '--query-steps', str(args.query_steps),
                    '--evaluation-every', str(args.evaluation_every), '--reviewed-recipes', str(recipe_path)], check=True)
    for directory in args.output.iterdir():
        if not directory.is_dir():
            continue
        for p in directory.glob('*.json'):
            config = json.loads(p.read_text())
            name = config['backbone']['name']
            if name == 'complex':
                config['recipe_reviewed'] = False
                config['execution_withheld_reason'] = 'No new scientific ComplEx training; existing reference only'
            else:
                recipe = recipes()[name]
                config['backbone'].update(recipe['backbone_overrides'])
                config['experiment_id'] += '-source-v2'
                if config['phase'] == 'pretrain':
                    config.update({key: value for key, value in recipe.items() if key != 'backbone_overrides'})
                config['maximum_seconds'] = args.maximum_seconds
                config['checkpoint_every'] = args.checkpoint_every
                config['source_hashes'] = sources()
            p.write_text(json.dumps(config, indent=2) + '\n')


if __name__ == '__main__':
    main()
