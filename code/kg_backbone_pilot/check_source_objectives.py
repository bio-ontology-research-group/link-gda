"""Synthetic checks against the downloaded LibKGE loss classes."""
import argparse
import ast
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from backbones import Backbone
from pretrain_objectives import sampled_loss, source_loss, normalize_phases
from source_recipes import recipes


class Base:
    def __init__(self, config):
        pass

    def _labels_as_matrix(self, scores, labels):
        if labels.ndim == 2:
            return labels
        return F.one_hot(labels, num_classes=scores.shape[1]).float()

    def _labels_as_indexes(self, scores, labels):
        return labels if labels.ndim == 1 else labels.argmax(dim=1)


def run(source):
    torch.set_num_threads(1)
    tree = ast.parse(source.read_text())
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in ('BCEWithLogitsKgeLoss', 'KLDivWithSoftmaxKgeLoss')]
    namespace = {'torch': torch, 'F': F, 'KgeLoss': Base}
    exec(compile(ast.Module(body=classes, type_ignores=[]), str(source), 'exec'), namespace)
    records = []
    for name, config in recipes().items():
        torch.manual_seed(0)
        overrides = config['backbone_overrides'].copy()
        overrides.pop('conve_dropout', None)
        model = Backbone(name, 17, 4, width=24, inverse_ids=[1, 0, 3, 2], conve_shape=4, **overrides).eval()
        triples = torch.tensor([[0, 0, 1], [2, 1, 3]])
        if config['objective'] == 'source-negative-sampling':
            rng = torch.get_rng_state()
            actual = sampled_loss(model, triples, config)
            torch.set_rng_state(rng)
            expected = 0
            for slot, count in enumerate(config['negative_samples']):
                if count == 0:
                    continue
                replacements = torch.randint(4 if slot == 1 else 17, (len(triples), count))
                corrupted = triples[:, None, :].expand(-1, count, -1).clone()
                corrupted[:, :, slot] = replacements
                scores = torch.cat((model.score(triples)[:, None], model.score(corrupted.reshape(-1, 3)).reshape(len(triples), count)), dim=1)
                labels = torch.zeros_like(scores)
                labels[:, 0] = 1
                loss = namespace['KLDivWithSoftmaxKgeLoss'](None) if config['sampled_loss'] == 'kl' else namespace['BCEWithLogitsKgeLoss'](None, offset=config['loss_offset'])
                expected = expected + loss(scores, labels) / len(triples)
            torch.testing.assert_close(actual, expected)
        else:
            actual = source_loss(model, triples, config)
            expected = namespace['KLDivWithSoftmaxKgeLoss'](None)(model.all_tail_scores(triples[:, 0], triples[:, 1], torch.arange(17)), triples[:, 2]) / len(triples)
            torch.testing.assert_close(actual, expected)
        parameters = tuple(model.parameters())
        left = torch.autograd.grad(actual, parameters, allow_unused=True)
        right = torch.autograd.grad(expected, parameters, allow_unused=True)
        for a, b in zip(left, right):
            assert (a is None) == (b is None)
            if a is not None:
                torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
                assert torch.isfinite(a).all()
        if name == 'rotate':
            before = model.score(triples).detach()
            normalize_phases(model)
            torch.testing.assert_close(model.score(triples), before, rtol=1e-4, atol=1e-5)
        records.append({'backbone': name, 'source_loss_value_and_gradients': True, 'finite_gradients': True})
    config = recipes()["distmult"]
    config["negative_samples"] = [3, 0, 4]
    model = Backbone("distmult", 17, 4, width=24, inverse_ids=[1, 0, 3, 2], **config["backbone_overrides"]).train()
    model.pretraining_mode = True
    rng = torch.get_rng_state()
    actual = sampled_loss(model, triples, config)
    torch.set_rng_state(rng)
    expected = 0.
    for slot, count in enumerate(config["negative_samples"]):
        if not count:
            continue
        replacements = torch.randint(17, (len(triples), count))
        positive = model.score(triples)
        unique, indexes = torch.unique(replacements, return_inverse=True)
        fixed = model.get_entity_emb(triples[:, 2 if slot == 0 else 0]) * model.get_relation_emb(triples[:, 1])
        targets = model.get_entity_emb(unique)
        negative = (fixed @ targets.T).gather(1, indexes.reshape_as(replacements))
        expected = expected + F.cross_entropy(torch.cat((positive[:, None], negative), 1), torch.zeros(len(triples), dtype=torch.long))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    left = torch.autograd.grad(actual, tuple(model.parameters()), allow_unused=True)
    right = torch.autograd.grad(expected, tuple(model.parameters()), allow_unused=True)
    for a, b in zip(left, right):
        if a is not None:
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    records.append({"backbone": "distmult", "training_dropout_source_batch_negative_masks_value_and_gradients_exact": True})
    return {'synthetic_only': True, 'source': str(source), 'checks': records}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.source)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
