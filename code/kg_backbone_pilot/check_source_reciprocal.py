"""Synthetic source-wrapper direction, loss, penalty and order-stream checks."""
import argparse
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from torch import nn
from backbones import Backbone
from source_recipes import recipes
from pretrain_objectives import source_loss
from matched_controls import graph_generator, canonical_view_record, canonical_row_indices
import numpy as np


def check():
    torch.set_num_threads(1)
    records = []
    vocabulary = {'r': 0, 'inverse:r': 1, 's': 2, 'inverse:s': 3}
    mirrored = np.asarray([[0, 0, 1], [1, 1, 0], [2, 2, 3], [3, 3, 2]])
    view = canonical_view_record(mirrored, vocabulary, True)
    selected = mirrored[canonical_row_indices(mirrored, view['forward_relation_ids'])]
    inverse_ids = [1, 0, 3, 2]
    tasks = [tuple(row) for row in selected] + [(int(t), inverse_ids[int(r)], int(h)) for h, r, t in selected]
    assert len(tasks) == len(set(tasks)) == len(mirrored)
    assert set(tasks) == set(map(tuple, mirrored))
    triples = torch.tensor([[0, 0, 1], [2, 2, 3]])
    for name, config in recipes().items():
        config = dict(config)
        config.update(source_reciprocal=name != 'rescal', source_bidirectional_loss=name in ('rescal', 'conve'))
        if config['objective'] == 'source-negative-sampling':
            config['negative_samples'] = [3, 0, 4]
        options = config['backbone_overrides'].copy()
        if name == 'conve':
            options['conve_variant'] = 'lmpnn-libkge-feature800-separate-bias'
        if name == 'rescal':
            options.update(rescal_canonical_ids=[0, 0, 1, 1], rescal_inverse_flags=[False, True, False, True])
        torch.manual_seed(0)
        model = Backbone(name, 17, 4, width=24, inverse_ids=[1, 0, 3, 2], conve_shape=4, **options).eval()
        if name == 'rescal':
            assert model._relation_embedding.weight.shape == (2, 24 * 24)
            forward = model.get_relation_emb(torch.tensor([0, 2])).reshape(2, 24, 24)
            reverse = model.get_relation_emb(torch.tensor([1, 3])).reshape(2, 24, 24)
            torch.testing.assert_close(reverse, forward.transpose(1, 2), rtol=0, atol=0)
            compact_gradient = torch.autograd.grad(reverse.sum(), model._relation_embedding.weight)[0]
            assert torch.equal(compact_gradient, torch.ones_like(compact_gradient))
        before = torch.get_rng_state()
        actual = source_loss(model, triples, config)
        torch.set_rng_state(before)
        expected = 0.
        if config['objective'] == 'source-negative-sampling':
            for slot, count in enumerate(config['negative_samples']):
                if not count:
                    continue
                replacement = torch.randint(17, (len(triples), count))
                rows, target_slot = triples, slot
                if slot == 0:
                    rows = torch.stack((triples[:, 2], model.inverse_ids[triples[:, 1]], triples[:, 0]), 1)
                    target_slot = 2
                negatives = rows[:, None].expand(-1, count, -1).clone()
                negatives[:, :, target_slot] = replacement
                logits = torch.cat((model.score(rows)[:, None], model.score(negatives.reshape(-1, 3)).reshape(len(triples), count)), 1)
                if config['sampled_loss'] == 'kl':
                    expected = expected + F.cross_entropy(logits, torch.zeros(len(triples), dtype=torch.long))
                else:
                    labels = torch.zeros_like(logits)
                    labels[:, 0] = 1
                    expected = expected + F.binary_cross_entropy_with_logits(logits + config['loss_offset'], labels, reduction='sum') / len(triples)
        else:
            for head in (False, True):
                rows = triples[:, None].expand(-1, 17, -1).clone()
                if head and config['source_reciprocal']:
                    rows = torch.stack((rows[:, :, 2], model.inverse_ids[rows[:, :, 1]], rows[:, :, 0]), -1)
                    rows[:, :, 2] = torch.arange(17)
                else:
                    rows[:, :, 0 if head else 2] = torch.arange(17)
                scores = model.score(rows.reshape(-1, 3)).reshape(len(triples), 17)
                expected = expected + F.cross_entropy(scores, triples[:, 0 if head else 2])
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        left = torch.autograd.grad(actual, tuple(model.parameters()), allow_unused=True)
        right = torch.autograd.grad(expected, tuple(model.parameters()), allow_unused=True)
        for a, b in zip(left, right):
            assert (a is None) == (b is None)
            if a is not None:
                assert torch.isfinite(a).all()
                torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
        if name in ('distmult', 'conve'):
            weights = config['factor_regularization_weights']
            factors = [model._entity_embedding(triples[:, 0]), model._entity_embedding(triples[:, 2])]
            penalty = weights['entity'] * sum(x.abs().pow(3).sum() for x in factors)
            for ids in (triples[:, 1], model.inverse_ids[triples[:, 1]]):
                penalty = penalty + weights['relation'] * model._relation_embedding(ids).abs().pow(3).sum()
            if name == 'conve':
                penalty = penalty + weights['entity'] * (model.bias[triples[:, 0]].abs().pow(3).sum() + model.bias[triples[:, 2]].abs().pow(3).sum())
                for ids in (triples[:, 1], model.inverse_ids[triples[:, 1]]):
                    penalty = penalty + weights['relation'] * model.relation_bias[ids].abs().pow(3).sum()
            penalty = penalty / len(triples)
            torch.testing.assert_close(model.regularization(triples, 'n3', weights, 'batch_occurrence', True), penalty, rtol=1e-6, atol=0.)
        if name == 'conve':
            assert isinstance(model.bn0, nn.Identity) and not model.bn1.affine and not model.bn2.affine
            assert torch.count_nonzero(model.bias) == model.num_entities and torch.count_nonzero(model.relation_bias) == model.num_relations
        records.append({'backbone': name, 'source_direction_loss_and_gradients': True, 'finite_gradients': True})
    initial = torch.Generator().manual_seed(0).get_state()
    actual, expected = graph_generator(initial), graph_generator(initial)
    for _ in range(3):
        torch.randint(17, (128, 192))
        assert torch.equal(torch.randperm(37, generator=actual), torch.randperm(37, generator=expected))
    saved = actual.get_state()
    next_order = torch.randperm(37, generator=actual)
    assert torch.equal(next_order, torch.randperm(37, generator=graph_generator(saved)))
    return {'synthetic_cpu_only': True, 'checks': records, 'mirrored_directional_task_coverage_exactly_once': True, 'compact_rescal_transpose_and_gradient': True, 'negative_sampling_does_not_perturb_graph_order': True, 'order_stream_resume_exact': True}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = check()
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
