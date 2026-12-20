"""Small CPU mathematical checks; synthetic tensors only."""
import argparse
import json
from pathlib import Path
import torch
from backbones import Backbone, NAMES, reciprocal_ids


def run():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    mapping = reciprocal_ids({'r': 2, 'inverse:r': 0, 's': 1, 'inverse:s': 3})
    records = []
    for name in NAMES:
        model = Backbone(name, 7, 4, width=24, inverse_ids=mapping, conve_shape=4).double().eval()
        h, t = torch.randn(3, 24, dtype=torch.double), torch.randn(3, 24, dtype=torch.double)
        r = model.get_relation_emb([0, 1, 2])
        forward, reverse = model.estimate_tail_emb(h, r), model.estimate_head_emb(t, r)
        assert forward.shape == reverse.shape == h.shape
        if name in ('complex', 'distmult', 'rescal'):
            torch.testing.assert_close((forward * t).sum(-1), (h * reverse).sum(-1))
        if name in ('transe', 'rotate'):
            torch.testing.assert_close(model.estimate_head_emb(forward, r), h)
        if name == 'rescal':
            matrix = r.reshape(3, 24, 24)
            torch.testing.assert_close(forward, torch.einsum('bi,bij->bj', h, matrix))
            torch.testing.assert_close(reverse, torch.einsum('bij,bj->bi', matrix, t))
        if name == 'conve':
            torch.testing.assert_close(reverse, model.estimate_tail_emb(t, model.get_relation_emb(mapping[:3])))
        triples = torch.tensor([[0, 0, 1], [2, 1, 3], [4, 2, 5]])
        all_scores = model.all_tail_scores(triples[:, 0], triples[:, 1], torch.arange(7))
        torch.testing.assert_close(model.score(triples), all_scores[torch.arange(3), triples[:, 2]])
        loss = torch.nn.functional.cross_entropy(all_scores, triples[:, 2])
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        cloned = Backbone(name, 7, 4, width=24, inverse_ids=mapping, conve_shape=4).double().eval()
        cloned.load_state_dict(model.state_dict(), strict=True)
        torch.testing.assert_close(model.score(triples), cloned.score(triples), rtol=0, atol=0)
        head = torch.randn(2, 24, dtype=torch.double, requires_grad=True)
        relation = model.get_relation_emb([0, 1]).detach().requires_grad_(True)
        assert torch.autograd.gradcheck(lambda a, b: model.estimate_tail_emb(a, b), (head, relation), fast_mode=True)
        assert torch.autograd.gradcheck(lambda a, b: model.estimate_head_emb(a, b), (head, relation), fast_mode=True)
        records.append({'backbone': name, 'passed': True, 'score_consistency': True, 'finite_gradients': True, 'gradcheck_both_directions': True, 'strict_state_roundtrip': True})
    return {'synthetic_only': True, 'test_data_opened': False, 'checks': records}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
