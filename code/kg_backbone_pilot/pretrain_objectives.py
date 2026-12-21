"""Source-informed LibKGE positive-labelled losses and uniform corruptions."""
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def sampled_loss(model, triples, config):
    assert config['sampling'] == {'distribution': 'uniform', 'replacement': True, 'filtered': False, 'shared': False}
    losses = []
    for slot, count in enumerate(config['negative_samples']):
        if count == 0:
            continue
        assert count > 0
        bound = model.num_relations if slot == 1 else model.num_entities
        replacements = torch.randint(bound, (len(triples), count), device='cpu').to(model.device)
        scored_triples, scored_slot = triples, slot
        if config.get('source_reciprocal', False) and slot == 0:
            scored_triples = torch.stack((triples[:, 2], model.inverse_ids[triples[:, 1]], triples[:, 0]), dim=1)
            scored_slot = 2
        positives = model.score(scored_triples)
        if model.name == "distmult":
            assert scored_slot in (0, 2)
            unique, inverse = torch.unique(replacements, return_inverse=True)
            fixed = model.get_entity_emb(scored_triples[:, 2 if scored_slot == 0 else 0]) * model.get_relation_emb(scored_triples[:, 1])
            targets = model.get_entity_emb(unique)
            negative = (fixed @ targets.T).gather(1, inverse.reshape_as(replacements))
            scores = torch.cat((positives[:, None], negative), dim=1)
        else:
            scores = triple_negative_scores(model, scored_triples, replacements, scored_slot, count, config, positives)
        if config["sampled_loss"] == "kl":
            loss = F.cross_entropy(scores, torch.zeros(len(triples), device=model.device, dtype=torch.long))
        else:
            assert config["sampled_loss"] == "bce"
            labels = torch.zeros_like(scores)
            labels[:, 0] = 1.
            loss = F.binary_cross_entropy_with_logits(scores + config["loss_offset"], labels, reduction="sum") / len(triples)
        losses.append(loss)
    assert losses
    return sum(losses)


def triple_negative_scores(model, triples, replacements, slot, count, config, positives):
    rows = triples[:, None, :].expand(-1, count, -1).clone()
    rows[:, :, slot] = replacements
    flat = rows.reshape(-1, 3)
    pieces = []
    for begin in range(0, len(flat), config['negative_score_chunk']):
        pieces.append(checkpoint(model.score, flat[begin:begin + config['negative_score_chunk']], use_reentrant=False))
    scores = torch.cat((positives[:, None], torch.cat(pieces).reshape(len(triples), count)), dim=1)
    return scores


def source_loss(model, triples, config):
    if config['objective'] == 'source-negative-sampling':
        return sampled_loss(model, triples, config)
    assert config['objective'] == 'source-one-vs-all'
    candidates = torch.arange(model.num_entities, device=model.device)
    scores = model.all_tail_scores(triples[:, 0], triples[:, 1], candidates)
    result = F.cross_entropy(scores, triples[:, 2])
    if config.get('source_bidirectional_loss', False):
        if config.get('source_reciprocal', False):
            head_scores = model.all_tail_scores(triples[:, 2], model.inverse_ids[triples[:, 1]], candidates)
        else:
            message = model.estimate_head_emb(model.get_entity_emb(triples[:, 2]), model.get_relation_emb(triples[:, 1]))
            head_scores = message @ model.get_entity_emb(candidates).T
        result = result + F.cross_entropy(head_scores, triples[:, 0])
    return result


def normalize_phases(model):
    if model.name == 'rotate':
        with torch.no_grad():
            model._relation_embedding.weight.add_(torch.pi).remainder_(2 * torch.pi).sub_(torch.pi)
