"""CPU shared-query integration checks on synthetic entities and queries only."""
import argparse
import json
from pathlib import Path
import torch
from backbones import Backbone, NAMES
from query_model import BackboneQueryModel
from original_model import QueryModel
from run import ce_loss


def run():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    records = []
    queries = [{'type': 'profile', 'hp_ids': [0], 'constants': {'s0': 0}, 'atoms': [['s0', 0, 'e1'], ['e1', 2, 'f']]},
               {'type': 'profile', 'hp_ids': [1], 'constants': {'s0': 1}, 'atoms': [['s0', 0, 'e1'], ['e1', 2, 'f']]}]
    positive, negative = torch.tensor([2, 3]), torch.tensor([[4, 5], [4, 5]])
    for name in NAMES:
        specification = {'name': name, 'entities': 7, 'relations': 4, 'width': 800, 'inverse_ids': [1, 0, 3, 2]}
        backbone = Backbone(**specification)
        model = BackboneQueryModel(specification, backbone.state_dict(), [0, 1], device='cpu').eval()
        scores = model.profile_scores(queries, torch.arange(7))
        assert scores.shape == (2, 7) and torch.isfinite(scores).all()
        loss = model.suite_loss(queries, positive, negative, 0, True)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        assert model.nbp._entity_embedding.weight.grad is not None
        if name == 'complex':
            native = QueryModel({'embeddings.0.weight': backbone._entity_embedding.weight.detach(),
                                 'embeddings.1.weight': backbone._relation_embedding.weight.detach()}, [0, 1], device='cpu').eval()
            native.layer.load_state_dict(model.layer.state_dict(), strict=False)
            torch.testing.assert_close(native.scores(queries, torch.arange(7)), scores, rtol=0, atol=0)
        model.train()
        singleton = model.profile_scores(queries[:1], torch.arange(7))
        assert torch.isfinite(singleton).all()
        small = Backbone(name, 7, 4, width=24, inverse_ids=[1, 0, 3, 2], conve_shape=4).eval()
        triples = torch.tensor([[0, 0, 1], [2, 1, 3]])
        exact = torch.nn.functional.cross_entropy(small.all_tail_scores(triples[:, 0], triples[:, 1], torch.arange(7)), triples[:, 2])
        chunked = ce_loss(small, triples, 3)
        torch.testing.assert_close(exact, chunked)
        expected_grad = torch.autograd.grad(exact, tuple(small.parameters()), allow_unused=True)
        actual_grad = torch.autograd.grad(chunked, tuple(small.parameters()), allow_unused=True)
        for expected, actual in zip(expected_grad, actual_grad):
            assert (expected is None) == (actual is None)
            if expected is not None:
                torch.testing.assert_close(expected, actual, rtol=1e-4, atol=1e-6)
        records.append({'backbone': name, 'query_forward_backward': True, 'backbone_trainable': True,
                        'singleton_train_mode': True, 'chunked_ce_value_and_gradients': True})
    return {'synthetic_only': True, 'test_data_opened': False, 'complex_matches_pinned_query_scores_exactly': True, 'checks': records}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = run()
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
