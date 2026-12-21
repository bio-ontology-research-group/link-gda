"""Isolated validation-only pilot with exact full-state resume and saved scores."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import time
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
from backbones import Backbone
from pretrain_objectives import source_loss, normalize_phases
from query_model import BackboneQueryModel, SUITE
from sampler import Sampler
from evaluate import evaluate
from metrics import selector
from state_compare import compare


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8388608), b''):
            digest.update(block)
    return digest.hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def dump(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def verified(directory, expected):
    directory = Path(directory)
    assert sha(directory / 'COMPLETE.json') == expected
    completion = json.loads((directory / 'COMPLETE.json').read_text())
    for name, record in completion['files'].items():
        assert 'test' not in name.lower(), ('TEST file refused', name)
        assert sha(directory / name) == (record['sha256'] if isinstance(record, dict) else record)
    return completion


def random_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_random(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


def atomic_checkpoint(path, value):
    temporary = path.with_suffix('.pt.tmp')
    with temporary.open('wb') as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def to_cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: to_cpu(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(to_cpu(item) for item in value)
    return value


def ce_loss(model, triples, chunk):
    """Exact 1-vs-all CE, with recomputed candidate blocks to bound distance-model memory."""
    message = model.estimate_tail_emb(model.get_entity_emb(triples[:, 0]), model.get_relation_emb(triples[:, 1]))
    target = model.pair_scores(message, model.get_entity_emb(triples[:, 2]))
    if model.name == 'conve':
        target = target + model.bias[triples[:, 2]]
    total = None
    for start in range(0, model.num_entities, chunk):
        ids = torch.arange(start, min(start + chunk, model.num_entities), device=model.device)
        def block(msg, candidate_ids):
            tails = model.get_entity_emb(candidate_ids)
            scores = model.pair_scores(msg[:, None, :], tails[None, :, :]) if model.name in ('transe', 'rotate') else msg @ tails.T
            if model.name == 'conve':
                scores = scores + model.bias[candidate_ids]
            return scores.logsumexp(dim=-1)
        part = checkpoint(block, message, ids, use_reentrant=False)
        total = part if total is None else torch.logaddexp(total, part)
    return (total - target).mean()


def run(config_path, output, pause_at_step=None):
    config = json.loads(Path(config_path).read_text())
    source_exposure = config.get('comparison_design') == 'lmpnn-source-recipes-equal-positive-exposure-v1'
    if source_exposure:
        from matched_controls import validate_source_exposure_schedule
        validate_source_exposure_schedule(config)
    assert config['format'] == 'kg-backbone-pilot-v1' and config['recipe_reviewed'] is True
    assert config['seed'] == 0 and config['scope']['fold'] == (0 if config['scope']['cohort'] == 'main' else 'excluded') and config['scope']['taxonomy_mode'] == 'original'
    assert config['phase'] in ('pretrain', 'query') and config['test_access'] is False
    assert config['maximum_steps'] >= 1 and config['evaluation_every'] >= 1
    assert config['maximum_steps'] % config['evaluation_every'] == 0 if config['phase'] == 'query' else True
    if config['phase'] == 'pretrain':
        assert config['objective'] in ('one-vs-all-cross-entropy', 'source-one-vs-all', 'source-negative-sampling')
        assert config['regularizer'] in ('none', 'l2', 'n3') and config['regularization_weight'] >= 0 and config['learning_rate'] > 0
    else:
        expected_bn = 'fixed-pretraining-running-statistics-no-affine' if config['backbone'].get('conve_variant') == 'lmpnn-libkge-feature800-separate-bias' else 'fixed-pretraining-running-statistics-affine-trainable'
        assert config['conve_query_batchnorm'] == expected_bn
        assert config['query_backbone_parameters'] == 'trainable'
    assert os.environ.get('PYTHONHASHSEED') == '0' and os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision('highest')
    device = config['device']
    synthetic = config.get('synthetic_cpu_check', False)
    assert (device == 'cuda' and torch.cuda.is_available()) or (device == 'cpu' and synthetic is True)
    if synthetic:
        assert config['backbone']['entities'] <= 512 and config['maximum_steps'] <= 5
        for key in ('graph_dir', 'bank_dir'):
            if key in config:
                path = Path(config[key]).resolve()
                assert str(path).startswith('/tmp/kg-backbone-driver-check-') and (path / 'SYNTHETIC_ONLY').is_file()
    for key in ('graph_dir', 'bank_dir'):
        if key in config:
            assert 'test' not in Path(config[key]).name.lower()
            verified(config[key], config[key.replace('_dir', '_complete_sha256')])
    protocol_record = config['frozen_query_protocol']
    assert sha(protocol_record['path']) == protocol_record['sha256']
    protocol = json.loads(Path(protocol_record['path']).read_text())
    assert protocol['status'] == 'FROZEN' and protocol['test_access'] is False
    if config['phase'] == 'query':
        assert config['bank_spec'] == protocol['admitted_banks'][config['bank_complete_sha256']]
        assert config['scope']['modality'] in config['bank_spec']['admitted_modalities']
        assert config['mixture'] == protocol['mixtures']['F13_sqrt']
        assert config['learning_rate'] == protocol['production_recipe']['learning_rate']
        assert config['temperature'] == protocol['production_recipe']['temperature']
        assert config['weight_decay'] == protocol['query_weight_decay']
    source_paths = list(Path(__file__).resolve().parent.glob('*.py')) + [SUITE / name for name in ('original_model.py', 'model.py', 'packed_encode.py', 'sampler.py', 'evaluate.py', 'metrics.py', 'state_compare.py')]
    source_paths += list((SUITE.parent / 'references').glob('official-*.py'))
    sources = {str(path.relative_to(Path(__file__).resolve().parents[1])): sha(path) for path in source_paths}
    assert sources == config['source_hashes']
    identity = {'config': config, 'sources': sources, 'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name() if device == 'cuda' else 'synthetic-cpu'}
    identity_sha = canonical(identity)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / 'writer.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (output / 'identity.json').exists():
        assert canonical(json.loads((output / 'identity.json').read_text())) == identity_sha
    else:
        for orphan in output.glob('*.tmp'):
            recovery = output / 'recovery'
            recovery.mkdir(exist_ok=True)
            os.replace(orphan, recovery / (str(time.time_ns()) + '-' + orphan.name))
        assert set(p.name for p in output.iterdir()) <= {'writer.lock', 'recovery'}
        dump(output / 'identity.json', identity)
    if (output / 'COMPLETE.json').exists():
        receipt = json.loads((output / 'COMPLETE.json').read_text())
        assert receipt['identity_sha256'] == identity_sha
        for name, digest in receipt['files'].items():
            assert sha(output / name) == digest
        return 0
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    phase = config['phase']
    data_order_generator = None
    training_indices = None
    training_size = None
    specification = config['backbone']
    if phase == 'pretrain':
        model = Backbone(**specification).to(device)
        graph = np.load(Path(config['graph_dir']) / 'triples.npy', mmap_mode='r')
        if source_exposure:
            assert len(graph) == config.get('source_graph_triples', config['training_triples'])
            if config.get('canonical_source_rows', False):
                from matched_controls import canonical_relation_view, canonical_row_indices, canonical_view_record
                vocabulary = json.loads((Path(config['graph_dir']) / 'vocabulary.json').read_text())
                forward_roles, canonical_ids, inverse_flags = canonical_relation_view(vocabulary['relations'])
                assert forward_roles == config['source_forward_relation_ids']
                if model.name == 'rescal':
                    assert canonical_ids == specification['rescal_canonical_ids'] and inverse_flags == specification['rescal_inverse_flags']
                training_indices = canonical_row_indices(graph, forward_roles)
                assert len(training_indices) == config['training_triples']
                if not config.get('synthetic_cpu_check', False):
                    observed_view = canonical_view_record(graph, vocabulary['relations'])
                    assert all(config['canonical_view'][key] == value for key, value in observed_view.items())
                    assert config['canonical_view']['mirrored_multiset_exact'] is True
            from matched_controls import reference_factor_controls, graph_generator
            common = reference_factor_controls(specification['entities'], specification['relations'])
            data_order_generator = graph_generator(common['order_rng'])
            del common
        training_size = len(training_indices) if training_indices is not None else len(graph)
        model.pretraining_mode = True
        optimizer_class = {'Adagrad': torch.optim.Adagrad, 'Adam': torch.optim.Adam}[config.get('optimizer', 'Adagrad')]
        optimizer = optimizer_class(model.parameters(), lr=config['learning_rate'])
        if config.get('normalize_rotate_phases', False):
            normalize_phases(model)
        sampler = None
    else:
        bank = json.loads((Path(config['bank_dir']) / 'bank.json').read_text())
        assert not any('test' in key.lower() for key in bank)
        assert sha(config['initializer_path']) == config['initializer_sha256']
        assert sha(Path(config['initializer_path']).parent / 'COMPLETE.json') == config['initializer_complete_sha256']
        initial = torch.load(config['initializer_path'], weights_only=False, map_location='cpu')
        assert initial['identity_sha256'] == config['initializer_identity_sha256']
        assert initial['backbone'] == specification and initial['scope'] == config['scope']
        assert initial['phase'] == 'pretrain' and initial['complete'] is True
        assert initial['graph_complete_sha256'] == config['graph_complete_sha256']
        assert len(bank['candidate_ids']) == config['bank_spec']['candidate_genes']
        assert config['scope']['cohort'] == config['bank_spec']['cohort'] and config['scope']['fold'] == config['bank_spec']['fold']
        assert specification['entities'] == config['bank_spec']['entity_count']
        model = BackboneQueryModel(specification, initial['model'], bank['hp_ids'], device, config['temperature'])
        if source_exposure:
            from matched_controls import reference_query_controls, install_shared_layer
            common = reference_query_controls(specification['entities'], specification['relations'])
            install_shared_layer(model.layer, common['shared_layer'])
            torch.set_rng_state(common['cpu_rng'])
            torch.cuda.manual_seed_all(0)
            del common
        optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
        sampler = Sampler(bank, config['mixture'], 0)
        assert sampler.ontology_slots == 96
    step, position, order, curve = 0, 0, None, []
    log = output / 'updates.jsonl'
    stopped = []
    signal.signal(signal.SIGTERM, lambda sig, frame: stopped.append(sig))
    signal.signal(signal.SIGINT, lambda sig, frame: stopped.append(sig))
    started = time.time()
    last_saved = None

    def deadline():
        return bool(stopped) or time.time() - started >= config['maximum_seconds']

    def pause(reason):
        save(reason)
        dump(output / 'PAUSED.json', {'step': step, 'signals': stopped, 'reason': reason})
        return 75

    def save(reason):
        nonlocal last_saved
        state = {'identity_sha256': identity_sha, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                 'rng': random_state(), 'sampler': sampler.state() if sampler else None, 'step': step,
                 'position': position, 'order': order, 'curve': curve, 'log_bytes': log.stat().st_size if log.exists() else 0,
                 'log_sha256': sha(log) if log.exists() else hashlib.sha256(b'').hexdigest()}
        if source_exposure:
            state['data_order_rng'] = data_order_generator.get_state() if data_order_generator is not None else None
        checkpoint_path = output / 'checkpoints' / ('state-%07d-%d.pt' % (step, time.time_ns()))
        checkpoint_path.parent.mkdir(exist_ok=True)
        atomic_checkpoint(checkpoint_path, state)
        dump(output / 'progress.json', {'identity_sha256': identity_sha, 'step': step, 'reason': reason, 'checkpoint': str(checkpoint_path.relative_to(output)), 'checkpoint_sha256': sha(checkpoint_path)})
        last_saved = (step, len(curve))

    if (output / 'progress.json').exists():
        progress = json.loads((output / 'progress.json').read_text())
        assert sha(output / progress['checkpoint']) == progress['checkpoint_sha256']
        state = torch.load(output / progress['checkpoint'], weights_only=False, map_location='cpu')
        assert state['identity_sha256'] == identity_sha
        model.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        step, position, order, curve = (state[key] for key in ('step', 'position', 'order', 'curve'))
        if source_exposure and data_order_generator is not None:
            data_order_generator.set_state(state['data_order_rng'])
        if sampler:
            sampler.restore(state['sampler'])
        restore_random(state['rng'])
        assert compare(state['rng'], random_state())['exact']
        raw = log.read_bytes() if log.exists() else b''
        assert hashlib.sha256(raw[:state['log_bytes']]).hexdigest() == state['log_sha256']
        if len(raw) > state['log_bytes']:
            (output / ('recovery-log-%d.bin' % time.time_ns())).write_bytes(raw[state['log_bytes']:])
            temporary = log.with_suffix('.rollback.tmp')
            with temporary.open('wb') as stream:
                stream.write(raw[:state['log_bytes']])
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, log)
        restored = {'model': {key: value.detach().cpu() for key, value in model.state_dict().items()}, 'optimizer': to_cpu(optimizer.state_dict()), 'sampler': sampler.state() if sampler else None, 'order': order, 'position': position, 'curve': curve}
        if source_exposure:
            restored['data_order_rng'] = data_order_generator.get_state() if data_order_generator is not None else None
        expected = {key: state[key] for key in restored}
        proof = compare(expected, restored)
        assert proof['exact']
        dump(output / ('restore-proof-%d.json' % time.time_ns()), {'step': step, 'full_state_exact': proof, 'rng_exact': True})
        last_saved = (step, len(curve))
        del state
        for orphan in list(output.rglob('*.tmp')) + ([output / 'PAUSED.json'] if (output / 'PAUSED.json').exists() else []):
            recovery = output / 'recovery'
            recovery.mkdir(exist_ok=True)
            os.replace(orphan, recovery / (str(time.time_ns()) + '-' + orphan.name))
    else:
        save('initial')
    while True:
        if deadline() or (pause_at_step is not None and step >= pause_at_step):
            return pause('signal_or_deadline' if deadline() else 'intentional_pause')
        if phase == 'query' and step % config['evaluation_every'] == 0 and not any(row['step'] == step for row in curve):
            model_path = output / ('model-step-%07d.pt' % step)
            if model_path.exists():
                saved_model = torch.load(model_path, weights_only=False, map_location='cpu')
                assert saved_model['identity_sha256'] == identity_sha and saved_model['step'] == step
                assert compare(saved_model['model'], {key: value.detach().cpu() for key, value in model.state_dict().items()})['exact']
                del saved_model
            else:
                atomic_checkpoint(model_path, {'model': model.state_dict(), 'backbone': specification, 'step': step, 'identity_sha256': identity_sha})
            result = evaluate(model, sampler, bank, config['bank_spec'], output / 'fits', step, identity_sha, sha(model_path), should_stop=deadline)
            if result is None:
                return pause('interrupted_evaluation')
            curve.append({'step': step, 'validation': result['validation'], 'checkpoint': str(model_path), 'checkpoint_sha256': sha(model_path)})
            dump(output / 'curve.json', curve)
            dump(output / 'selection.json', {name: selector(curve, name) for name in ('raw', 'calibrated')})
            save('evaluated')
        if step == config['maximum_steps']:
            break
        begun = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        if phase == 'pretrain':
            if order is None or position == training_size:
                order, position = torch.randperm(training_size, generator=data_order_generator), 0
            indices = order[position:position + config['batch_size']]
            selected = training_indices[indices.numpy()] if training_indices is not None else indices.numpy()
            triples = torch.as_tensor(np.array(graph[selected], copy=True), device=device, dtype=torch.long)
            fit = ce_loss(model, triples, config['candidate_chunk']) if config['objective'] == 'one-vs-all-cross-entropy' else source_loss(model, triples, config)
            regularization = model.regularization(triples, config['regularizer'], config.get('factor_regularization_weights'), config.get('regularization_mode', 'batch_occurrence'), config.get('source_reciprocal', False)) * config['regularization_weight']
            loss = fit + regularization
            position += len(indices)
        else:
            queries, positive, negative, receipt = sampler.draw(step)
            loss = model.suite_loss(queries, torch.tensor(positive, device=device), torch.tensor(negative, device=device), sampler.ontology_slots, True)
            position += len(queries)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        optimizer.step()
        if phase == 'pretrain' and config.get('normalize_rotate_phases', False):
            normalize_phases(model)
        if device == 'cuda':
            torch.cuda.synchronize()
        step += 1
        with log.open('a') as stream:
            stream.write(json.dumps({'step': step, 'loss': loss.item(), 'seconds': time.time() - begun, 'peak_cuda_bytes': torch.cuda.max_memory_allocated() if device == 'cuda' else 0, 'phase': phase}) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        if step % config['checkpoint_every'] == 0 and not (phase == 'query' and step % config['evaluation_every'] == 0):
            save('periodic')
    if last_saved != (step, len(curve)):
        save('terminal')
    if phase == 'pretrain':
        atomic_checkpoint(output / 'initializer.pt', {'model': model.state_dict(), 'backbone': specification, 'scope': config['scope'],
                                                     'step': step, 'phase': phase, 'complete': True, 'identity_sha256': identity_sha, 'graph_complete_sha256': config['graph_complete_sha256']})
    committed = {}
    for path in output.rglob('*'):
        relative = path.relative_to(output)
        if not path.is_file() or 'recovery' in relative.parts or path.name in ('writer.lock', 'COMPLETE.json', 'PAUSED.json') or path.name.endswith('.tmp'):
            continue
        if deadline():
            return pause('finalization_deadline')
        committed[str(relative)] = sha(path)
    dump(output / 'COMPLETE.json', {'identity_sha256': identity_sha, 'step': step, 'elapsed_seconds': time.time() - started,
                                  'files': committed})
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--pause-at-step', type=int)
    args = parser.parse_args()
    raise SystemExit(run(args.config, args.output, args.pause_at_step))
