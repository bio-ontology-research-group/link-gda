"""Prepare fixed qualification cells from existing frozen graphs/banks; no TEST access."""
import argparse
import json
from pathlib import Path
from backbones import NAMES, reciprocal_ids
from query_model import SUITE
from run import sha


def sources():
    paths = list(Path(__file__).resolve().parent.glob('*.py'))
    paths += [SUITE / name for name in ('original_model.py', 'model.py', 'packed_encode.py', 'sampler.py', 'evaluate.py', 'metrics.py', 'state_compare.py')]
    paths += list((SUITE.parent / 'references').glob('official-*.py'))
    return {str(path.relative_to(Path(__file__).resolve().parents[1])): sha(path) for path in paths}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--query-protocol', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--run-root', type=Path)
    parser.add_argument('--scope', choices=('qualification', 'all'), default='qualification')
    parser.add_argument('--pretrain-steps', type=int, default=50)
    parser.add_argument('--query-steps', type=int, default=10)
    parser.add_argument('--evaluation-every', type=int, default=10)
    parser.add_argument('--reviewed-recipes', type=Path)
    parser.add_argument('--bind-initializer', type=Path)
    parser.add_argument('--query-config', type=Path)
    args = parser.parse_args()
    if args.bind_initializer:
        config = json.loads(args.query_config.read_text())
        assert config['phase'] == 'query'
        receipt = json.loads((args.bind_initializer.parent / 'COMPLETE.json').read_text())
        assert receipt['files']['initializer.pt'] == sha(args.bind_initializer)
        config['initializer_path'] = str(args.bind_initializer.resolve())
        config['initializer_sha256'] = sha(args.bind_initializer)
        assert config['source_hashes'] == sources(), 'Source drift: regenerate configs before any run'
        identity = json.loads((args.bind_initializer.parent / 'identity.json').read_text())
        from run import canonical
        assert canonical(identity) == receipt['identity_sha256']
        assert identity['sources'] == sources() and identity['config']['recipe_reviewed'] is True
        config['initializer_identity_sha256'] = receipt['identity_sha256']
        config['initializer_complete_sha256'] = sha(args.bind_initializer.parent / 'COMPLETE.json')
        args.query_config.write_text(json.dumps(config, indent=2) + '\n')
        return
    assert all((args.inputs, args.query_protocol, args.output, args.run_root))
    assert not args.output.exists(), 'Preserve existing configs'
    args.output.mkdir(parents=True)
    protocol = json.loads(args.query_protocol.read_text())
    assert protocol['status'] == 'FROZEN' and protocol['production_recipe'] is not None
    recipes = json.loads(args.reviewed_recipes.read_text()) if args.reviewed_recipes else {}
    cells = [('main', 'PFS')]
    if args.scope == 'all':
        cells = [('main', name) for name in ('P', 'PS', 'PF', 'PFS', 'S', 'F', 'FS')] + [('excluded', name) for name in ('S', 'F', 'FS')]
    manifest = []
    for cohort, modality in cells:
        graph = args.inputs / ('graphs/fold0/' + modality if cohort == 'main' else 'excluded/graphs/' + modality)
        bank = args.inputs / ('banks/fold0' if cohort == 'main' else 'excluded/bank')
        graph, bank = graph.resolve(), bank.resolve()
        vocabulary = json.loads((graph / 'vocabulary.json').read_text())
        bank_hash = sha(bank / 'COMPLETE.json')
        assert bank_hash in protocol['admitted_banks'], ('bank is not admitted by protocol', str(bank), bank_hash)
        spec = protocol['admitted_banks'][bank_hash]
        assert spec['cohort'] == cohort and modality in spec['admitted_modalities']
        for name in NAMES:
            identifier = '%s-%s-%s-fold%s-seed0-pt%d-q%d' % (name, cohort, modality, spec['fold'], args.pretrain_steps, args.query_steps)
            backbone = {'name': name, 'entities': len(vocabulary['entities']), 'relations': len(vocabulary['relations']), 'width': 800,
                        'inverse_ids': reciprocal_ids(vocabulary['relations'])}
            reviewed = name in recipes and recipes[name].get('reviewed') is True
            recipe = recipes.get(name, {})
            common = {'format': 'kg-backbone-pilot-v1', 'experiment_id': identifier, 'recipe_reviewed': reviewed, 'test_access': False,
                      'seed': 0, 'scope': {'cohort': cohort, 'modality': modality, 'fold': spec['fold'], 'taxonomy_mode': 'original'},
                      'backbone': backbone, 'source_hashes': sources(), 'device': 'cuda', 'maximum_seconds': 9000, 'checkpoint_every': 10,
                      'recipe_provenance': recipe.get('provenance', 'UNREVIEWED: pretraining objective and regularization require explicit review'),
                      'evaluation_every': args.evaluation_every, 'frozen_query_protocol': {'path': str(args.query_protocol.resolve()), 'sha256': sha(args.query_protocol)}}
            pretrain = {**common, 'phase': 'pretrain', 'maximum_steps': args.pretrain_steps, 'graph_dir': str(graph),
                        'graph_complete_sha256': sha(graph / 'COMPLETE.json'), 'objective': 'one-vs-all-cross-entropy',
                        'batch_size': 1000, 'candidate_chunk': 64 if name in ('transe', 'rotate') else 4096,
                        'learning_rate': recipe.get('learning_rate'), 'regularizer': recipe.get('regularizer'),
                        'regularization_weight': recipe.get('regularization_weight'),
                        'factor_regularization_weights': recipe.get('factor_regularization_weights'),
                        'regularization_mode': recipe.get('regularization_mode', 'batch_occurrence')}
            query = {**common, 'graph_complete_sha256': sha(graph / 'COMPLETE.json'), 'phase': 'query', 'maximum_steps': args.query_steps, 'bank_dir': str(bank), 'bank_complete_sha256': bank_hash,
                     'bank_spec': spec, 'initializer_path': str((args.run_root / identifier / 'pretrain/initializer.pt').resolve()), 'initializer_sha256': None,
                     'learning_rate': protocol['production_recipe']['learning_rate'], 'temperature': protocol['production_recipe']['temperature'],
                     'weight_decay': protocol['query_weight_decay'], 'mixture': protocol['mixtures']['F13_sqrt'],
                     'conve_query_batchnorm': 'fixed-pretraining-running-statistics-affine-trainable', 'query_backbone_parameters': 'trainable'}
            folder = args.output / identifier
            folder.mkdir()
            for phase, config in (('pretrain', pretrain), ('query', query)):
                (folder / (phase + '.json')).write_text(json.dumps(config, indent=2) + '\n')
            manifest.append({'id': identifier, 'backbone': name, 'cohort': cohort, 'modality': modality,
                             'recipe_reviewed': reviewed, 'config_dir': str(folder), 'output_dir': str(args.run_root / identifier)})
    (args.output / 'manifest.json').write_text(json.dumps({'status': 'PREPARED_NOT_SUBMITTED', 'cells': manifest}, indent=2) + '\n')


if __name__ == '__main__':
    main()
