"""Exact full-target scores with a guarded Euclidean GEMM implementation."""
import torch
from torch.utils.checkpoint import checkpoint


def euclidean_scores(message, candidates):
    """Return negative L2 distances, resolving cancellation by direct norms."""
    left = message.square().sum(-1, keepdim=True)
    right = candidates.square().sum(-1).unsqueeze(0)
    squared = left + right - 2 * (message @ candidates.T)
    threshold = 32 * torch.finfo(message.dtype).eps * (left + right)
    scores = -squared.clamp_min(torch.finfo(message.dtype).tiny).sqrt()
    rows, columns = torch.where(squared <= threshold)
    direct = -(message[rows] - candidates[columns]).norm(p=2, dim=-1)
    return scores.index_put((rows, columns), direct)


def target_scores(model, message, candidate_ids):
    """Use the same model score and all targets without distance broadcasts."""
    candidates = model.get_entity_emb(candidate_ids)
    if model.name in ('transe', 'rotate'):
        assert model.distance_p == 2
        return model.margin + euclidean_scores(message, candidates)
    scores = message @ candidates.T
    return scores + model.bias[candidate_ids] if model.name == 'conve' else scores


def full_cross_entropy(model, triples, candidate_chunk=4096):
    """Accumulate an exact full-entity denominator with recomputation."""
    message = model.estimate_tail_emb(model.get_entity_emb(triples[:, 0]), model.get_relation_emb(triples[:, 1]))
    positive = model.pair_scores(message, model.get_entity_emb(triples[:, 2]))
    if model.name == 'conve':
        positive = positive + model.bias[triples[:, 2]]
    denominator = None
    for begin in range(0, model.num_entities, candidate_chunk):
        ids = torch.arange(begin, min(begin + candidate_chunk, model.num_entities), device=model.device)
        values = checkpoint(lambda msg, candidates: target_scores(model, msg, candidates).logsumexp(-1), message, ids, use_reentrant=False)
        denominator = values if denominator is None else torch.logaddexp(denominator, values)
    return (denominator - positive).mean()
