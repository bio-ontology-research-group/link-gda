"""Synthetic distance and full-CE value/gradient equivalence checks."""
import argparse
import json
from pathlib import Path
import torch
from backbones import Backbone
from matched_scores import euclidean_scores, full_cross_entropy


def check():
    torch.set_num_threads(1)
    records = []
    for dtype in (torch.float32, torch.float64):
        for scale in (.001, 1., 1000.):
            torch.manual_seed(0)
            left = (torch.randn(5, 24, dtype=dtype) * scale).requires_grad_()
            right = (torch.randn(7, 24, dtype=dtype) * scale).requires_grad_()
            with torch.no_grad():
                right[0].copy_(left[0])
                right[1].copy_(left[1] + scale * 1e-7)
            fast = euclidean_scores(left, right)
            direct = -(left[:, None] - right[None]).norm(p=2, dim=-1)
            tolerance = 3e-6 if dtype == torch.float32 else 1e-12
            torch.testing.assert_close(fast, direct, rtol=tolerance, atol=tolerance * scale)
            gradients = torch.autograd.grad(fast.sum(), (left, right), retain_graph=True)
            expected = torch.autograd.grad(direct.sum(), (left, right))
            for actual, target in zip(gradients, expected):
                assert torch.isfinite(actual).all()
                torch.testing.assert_close(actual, target, rtol=tolerance * 10, atol=tolerance * 10)
            records.append({'dtype': str(dtype), 'scale': scale, 'zero_and_near_zero_finite': True})
    for name in ('complex', 'rescal', 'transe', 'distmult', 'conve', 'rotate'):
        torch.manual_seed(0)
        model = Backbone(name, 17, 4, width=24, inverse_ids=[1, 0, 3, 2], conve_shape=4, distance_p=2).eval()
        triples = torch.tensor([[0, 0, 1], [2, 1, 3], [4, 2, 5]])
        fast = full_cross_entropy(model, triples, candidate_chunk=6)
        rows = triples[:, None, :].expand(-1, model.num_entities, -1).clone()
        rows[:, :, 2] = torch.arange(model.num_entities)
        direct = torch.nn.functional.cross_entropy(model.score(rows.reshape(-1, 3)).reshape(len(triples), -1), triples[:, 2])
        torch.testing.assert_close(fast, direct, rtol=1e-5, atol=1e-6)
        actual = torch.autograd.grad(fast, tuple(model.parameters()), allow_unused=True)
        expected = torch.autograd.grad(direct, tuple(model.parameters()), allow_unused=True)
        for a, b in zip(actual, expected):
            assert (a is None) == (b is None)
            if a is not None:
                assert torch.isfinite(a).all()
                torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
        records.append({'backbone': name, 'full_ce_and_gradients': True})
    return {'synthetic_cpu_only': True, 'checks': records}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = check()
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
