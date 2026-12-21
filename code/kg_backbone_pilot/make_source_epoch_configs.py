"""Prepare held source-recipe adaptations with equal complete-epoch exposure."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
from make_configs import sources
from matched_controls import canonical_relation_view, canonical_view_record
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--query-protocol', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--maximum-seconds', type=int, default=9000)
    args = parser.parse_args()
    assert not args.output.exists()
    templates = args.output.with_name(args.output.name + '-templates')
    subprocess.run([sys.executable, str(Path(__file__).with_name('make_source_configs.py')), '--inputs', str(args.inputs), '--query-protocol', str(args.query_protocol),
                    '--output', str(templates), '--run-root', str(args.run_root), '--pretrain-steps', '10000', '--query-steps', '20000',
                    '--evaluation-every', '500', '--maximum-seconds', str(args.maximum_seconds), '--checkpoint-every', '5000'], check=True)
    args.output.mkdir()
    vocabulary = json.loads((args.inputs / 'graphs/fold0/PFS/vocabulary.json').read_text())
    forward_roles, canonical_ids, inverse_flags = canonical_relation_view(vocabulary['relations'])
    view = canonical_view_record(np.load(args.inputs / "graphs/fold0/PFS/triples.npy", mmap_mode="r"), vocabulary["relations"], True)
    assert view["source_rows"] == 4222290 and view["canonical_rows"] == 2111145
    (args.output / "canonical-view-audit.json").write_text(json.dumps(view, indent=2) + "\n")
    rows = []
    for name in ('rescal', 'transe', 'distmult', 'conve', 'rotate'):
        template = templates / (name + '-main-PFS-fold0-seed0-pt10000-q20000')
        pretrain = json.loads((template / 'pretrain.json').read_text())
        per_epoch = math.ceil(2111145 / pretrain['batch_size'])
        updates = per_epoch * 250
        identifier = name + '-main-PFS-fold0-seed0-e250-pt' + str(updates) + '-q20000-source-v3'
        directory = args.output / identifier
        directory.mkdir()
        for phase in ('pretrain', 'query'):
            config = json.loads((template / (phase + '.json')).read_text())
            config.update({'experiment_id': identifier, 'comparison_design': 'lmpnn-source-recipes-equal-positive-exposure-v1', 'source_recipe_reviewed': False,
                           'training_triples': 2111145, 'source_graph_triples': 4222290, 'canonical_source_rows': True, 'source_forward_relation_ids': forward_roles, 'canonical_view': view,
                           'directional_queries_per_row': 2, 'input_row_presentations': 527786250, 'epochs': 250, 'positive_presentations': 1055572500, 'steps_per_epoch': per_epoch,
                           'common_data_order': 'original-complex-post-constructor-seed0', 'common_shared_initialization': 'original-complex-constructor-seed0',
                           'common_query_rng': 'original-complex-post-layer-seed0', 'pretrain_validation': 'none-fixed-exposure-no-scheduler-no-early-stop',
                           'source_reciprocal': name != 'rescal', 'source_bidirectional_loss': name in ('rescal', 'conve'),
                           'maximum_steps': updates if phase == 'pretrain' else 20000, 'checkpoint_every': per_epoch * 10 if phase == 'pretrain' else 5000,
                           'source_hashes': sources(), 'execution_withheld_reason': 'Source/code/reciprocal/architecture adaptation review and root admission pending'})
            if name == 'rescal':
                config['backbone']['rescal_canonical_ids'] = canonical_ids
                config['backbone']['rescal_inverse_flags'] = inverse_flags
            if name == 'conve':
                config['backbone']['conve_variant'] = 'lmpnn-libkge-feature800-separate-bias'
                config['conve_query_batchnorm'] = 'fixed-pretraining-running-statistics-no-affine'
            if phase == 'query':
                config['initializer_path'] = str((args.run_root / identifier / 'pretrain/initializer.pt').resolve())
                config['initializer_sha256'] = None
            (directory / (phase + '.json')).write_text(json.dumps(config, indent=2) + '\n')
        rows.append({'id': identifier, 'backbone': name, 'batch_size': pretrain['batch_size'], 'steps_per_epoch': per_epoch, 'epochs': 250,
                     'pretrain_updates': updates, 'input_row_presentations': 527786250, 'positive_presentations': 1055572500, 'query_updates': 20000, 'reviewed': False})
    (args.output / 'manifest.json').write_text(json.dumps({'design': 'LMPNN-linked source-recipe adaptation with equal positive row exposure and downstream controls',
                                                         'test_access': False, 'new_complex': False, 'launchable': False, 'rows': rows}, indent=2) + '\n')


if __name__ == '__main__':
    main()
