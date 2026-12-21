"""Frozen exposure and common random controls for the matched backbone redo."""
import torch
from torch import nn
from query_model import official_classes


TRAINING_TRIPLES = 4222290
BATCH_SIZE = 1000
EPOCHS = 250
STEPS_PER_EPOCH = 4223
PRETRAIN_UPDATES = 1055750
POSITIVE_PRESENTATIONS = 1055572500
QUERY_UPDATES = 20000
EVALUATION_EVERY = 500


def reference_factor_controls(entities, relations, width=800, seed=0):
    """Recreate original factor values and the post-constructor graph-order RNG."""
    assert width % 2 == 0
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator(device='cpu').manual_seed(seed).get_state())
        tables = nn.ModuleList([nn.Embedding(size, width, sparse=True) for size in (entities, relations)])
        with torch.no_grad():
            for table in tables:
                table.weight.mul_(.001)
        state = torch.get_rng_state().clone()
        entity, relation = (table.weight.detach() for table in tables)
    return {'entity': entity, 'relation_vector': relation, 'order_rng': state}


def reference_query_controls(entities, relations, width=800, seed=0):
    """Recover common shared-layer initial tensors and post-construction CPU RNG."""
    assert width == 800
    Complex, Layer = official_classes()
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator(device='cpu').manual_seed(seed).get_state())
        reference = Complex(entities, relations, width // 2, device='cpu')
        layer = Layer(2048, reference, layers=2, agg_func='mean', pre_norm=True)
        state = {key: value.detach().clone() for key, value in layer.state_dict().items() if not key.startswith('nbp.')}
        rng = torch.get_rng_state().clone()
    return {'shared_layer': state, 'cpu_rng': rng}


def install_shared_layer(layer, state):
    """Install only common CLMPT parameters, leaving backbone parameters separate."""
    current = layer.state_dict()
    expected = {key for key in current if not key.startswith('nbp.')}
    assert set(state) == expected
    assert all(current[key].shape == value.shape and current[key].dtype == value.dtype for key, value in state.items())
    result = layer.load_state_dict(state, strict=False)
    assert not result.unexpected_keys and all(key.startswith('nbp.') for key in result.missing_keys)


def graph_generator(state):
    """Create an explicit order stream independent of architecture construction."""
    generator = torch.Generator(device='cpu')
    generator.set_state(state)
    return generator


def validate_matched_schedule(config):
    """Reject partial budgets and unresolved protocol choices before execution."""
    assert config['seed'] == 0 and config['scope'] == {'cohort': 'main', 'modality': 'PFS', 'fold': 0, 'taxonomy_mode': 'original'}
    assert config['test_access'] is False
    assert config['backbone']['width'] == 800
    if config['phase'] == 'pretrain':
        assert config['batch_size'] == BATCH_SIZE and config['maximum_steps'] == PRETRAIN_UPDATES
        assert config['training_triples'] == TRAINING_TRIPLES and config['epochs'] == EPOCHS
        assert config['positive_presentations'] == POSITIVE_PRESENTATIONS
        assert config['optimizer'] == 'Adagrad' and config['learning_rate'] == .2
        assert config['objective'] == 'matched-full-entity-cross-entropy'
        assert config['regularizer_decision_reviewed'] is True
    else:
        assert config['phase'] == 'query' and config['maximum_steps'] == QUERY_UPDATES
        assert config['evaluation_every'] == EVALUATION_EVERY
        assert config['learning_rate'] == .0001 and config['temperature'] == .1 and config['weight_decay'] == .0001
        assert config['common_shared_initialization'] == 'original-complex-constructor-seed0'
        assert config['common_query_rng'] == 'original-complex-post-layer-seed0'


def validate_source_exposure_schedule(config):
    """Require fixed positive exposure and frozen downstream controls for native recipes."""
    import math
    assert config['comparison_design'] == 'lmpnn-source-recipes-equal-positive-exposure-v1'
    assert config['seed'] == 0 and config['scope'] == {'cohort': 'main', 'modality': 'PFS', 'fold': 0, 'taxonomy_mode': 'original'}
    assert config['test_access'] is False and config['backbone']['width'] == 800
    assert config['backbone']['name'] != 'complex'
    assert config['source_recipe_reviewed'] is True
    assert config['common_data_order'] == 'original-complex-post-constructor-seed0'
    if config.get('synthetic_cpu_check', False):
        assert config['purpose'] == 'synthetic-control-continuation' and config['device'] == 'cpu'
        assert config['phase'] == 'pretrain' and config['maximum_steps'] <= 5
        assert config['backbone']['entities'] <= 512 and config['training_triples'] <= 512
        return
    if config['phase'] == 'pretrain':
        assert config['epochs'] == EPOCHS and config['training_triples'] == TRAINING_TRIPLES // 2
        assert config['source_graph_triples'] == TRAINING_TRIPLES and config['canonical_source_rows'] is True
        assert config['directional_queries_per_row'] == 2
        assert config['input_row_presentations'] == EPOCHS * (TRAINING_TRIPLES // 2)
        assert config['positive_presentations'] == POSITIVE_PRESENTATIONS
        assert config['maximum_steps'] == EPOCHS * math.ceil((TRAINING_TRIPLES // 2) / config['batch_size'])
        assert config['objective'] in ('source-one-vs-all', 'source-negative-sampling')
        assert config['pretrain_validation'] == 'none-fixed-exposure-no-scheduler-no-early-stop'
    else:
        assert config['phase'] == 'query' and config['maximum_steps'] == QUERY_UPDATES
        assert config['evaluation_every'] == EVALUATION_EVERY
        assert config['learning_rate'] == .0001 and config['temperature'] == .1 and config['weight_decay'] == .0001
        assert config['common_shared_initialization'] == 'original-complex-constructor-seed0'
        assert config['common_query_rng'] == 'original-complex-post-layer-seed0'


def canonical_relation_view(relations):
    """Resolve forward roles and a tied RESCAL map from explicit vocabulary names."""
    from backbones import reciprocal_ids
    inverse = reciprocal_ids(relations)
    forward = sorted(int(index) for name, index in relations.items() if not name.startswith('inverse:'))
    assert len(forward) * 2 == len(relations)
    mapping, flags = [None] * len(relations), [False] * len(relations)
    for base, index in enumerate(forward):
        mapping[index] = mapping[inverse[index]] = base
        flags[inverse[index]] = True
    assert all(value is not None for value in mapping)
    return forward, mapping, flags


def canonical_row_indices(triples, forward_roles):
    """Return an in-memory index view; retain the frozen full graph unchanged."""
    import numpy as np
    return np.flatnonzero(np.isin(triples[:, 1], forward_roles))


def canonical_view_record(triples, relations, prove_multiplicity=False):
    """Pin the named-role view and optionally prove exact inverse multisets."""
    import hashlib
    import numpy as np
    from backbones import reciprocal_ids
    forward, _, _ = canonical_relation_view(relations)
    indices = canonical_row_indices(triples, forward)
    rows = np.asarray(triples[indices])
    record = {'source_rows': len(triples), 'canonical_rows': len(indices), 'forward_relation_ids': forward,
              'index_sha256': hashlib.sha256(np.asarray(indices, dtype='<i8').tobytes()).hexdigest(),
              'triples_sha256': hashlib.sha256(np.asarray(rows, dtype='<i8').tobytes()).hexdigest(),
              'digest_encoding': 'C-order little-endian int64', 'directional_queries_per_row': 2}
    if prove_multiplicity:
        inverse = np.asarray(reciprocal_ids(relations))
        expected = rows[:, [2, 1, 0]].copy()
        expected[:, 1] = inverse[rows[:, 1]]
        actual = np.asarray(triples[np.flatnonzero(~np.isin(triples[:, 1], forward))])
        def ordered(values):
            return values[np.lexsort((values[:, 2], values[:, 1], values[:, 0]))]
        expected, actual = ordered(expected), ordered(actual)
        assert np.array_equal(expected, actual)
        sorted_rows = ordered(rows)
        duplicates = int(np.all(sorted_rows[1:] == sorted_rows[:-1], axis=1).sum())
        assert duplicates == 0 and len(rows) * 2 == len(triples)
        record.update(mirrored_multiset_exact=True, canonical_duplicate_rows=duplicates, inverse_rows=len(actual))
    return record
