"""LMPNN Appendix D operators; explicit experimental pretraining adapters."""
import torch
from torch import nn
import torch.nn.functional as F

NAMES = ('complex', 'rescal', 'transe', 'distmult', 'conve', 'rotate')


def reciprocal_ids(relations):
    """Resolve vocabulary names; never infer reciprocals from numeric adjacency."""
    assert set(map(int, relations.values())) == set(range(len(relations)))
    result = [None] * len(relations)
    for name, index in relations.items():
        other = name[len('inverse:'):] if name.startswith('inverse:') else 'inverse:' + name
        assert other in relations, ('missing reciprocal', name)
        result[index] = int(relations[other])
    assert all(result[result[i]] == i and result[i] != i for i in range(len(result)))
    return result


class Backbone(nn.Module):
    def __init__(self, name, entities, relations, width=800, inverse_ids=None, init_size=.001,
                 conve_shape=20, conve_dropout=(.2, .3, .2), margin=12., distance_p=1, initialization=None, entity_dropout=0., relation_dropout=0., conve_variant='author', rescal_canonical_ids=None, rescal_inverse_flags=None):
        super().__init__()
        assert name in NAMES and width % 2 == 0
        self.name, self.width = name, width
        self.num_entities, self.num_relations = entities, relations
        self.margin, self.distance_p = margin, distance_p
        self.pretraining_mode = False
        self.conve_variant = conve_variant
        self.entity_dropout = nn.Dropout(max(0., entity_dropout))
        self.relation_dropout = nn.Dropout(max(0., relation_dropout))
        self._entity_embedding = nn.Embedding(entities, width)
        relation_width = width * width if name == 'rescal' else width // 2 if name == 'rotate' else width
        relation_tables = relations
        if name == 'rescal' and rescal_canonical_ids is not None:
            assert len(rescal_canonical_ids) == relations and len(rescal_inverse_flags) == relations
            relation_tables = max(rescal_canonical_ids) + 1
            assert relation_tables * 2 == relations
            self.register_buffer('rescal_canonical_ids', torch.tensor(rescal_canonical_ids, dtype=torch.long))
            self.register_buffer('rescal_inverse_flags', torch.tensor(rescal_inverse_flags, dtype=torch.bool))
        self._relation_embedding = nn.Embedding(relation_tables, relation_width)
        assert inverse_ids is not None and len(inverse_ids) == relations
        self.register_buffer('inverse_ids', torch.tensor(inverse_ids, dtype=torch.long))
        with torch.no_grad():
            self._entity_embedding.weight.mul_(init_size)
            self._relation_embedding.weight.mul_(init_size)
        if name in ('rescal', 'transe', 'distmult'):
            nn.init.xavier_uniform_(self._entity_embedding.weight)
            nn.init.xavier_uniform_(self._relation_embedding.weight)
        if name == 'conve':
            assert width % conve_shape == 0 and conve_shape >= 3 and width // conve_shape >= 3
            self.grid = (conve_shape, width // conve_shape)
            self.input_dropout = nn.Dropout(conve_dropout[0])
            self.hidden_dropout = nn.Dropout(conve_dropout[1])
            self.feature_dropout = nn.Dropout2d(conve_dropout[2])
            self.bn0, self.bn1, self.bn2 = nn.BatchNorm2d(1), nn.BatchNorm2d(32), nn.BatchNorm1d(width)
            if conve_variant == 'lmpnn-libkge-feature800-separate-bias':
                self.bn0, self.bn1, self.bn2 = nn.Identity(), nn.BatchNorm2d(32, affine=False), nn.BatchNorm1d(width, affine=False)
            else:
                assert conve_variant == 'author'
            self.conv = nn.Conv2d(1, 32, (3, 3), bias=True)
            self.fc = nn.Linear(32 * (2 * self.grid[0] - 2) * (self.grid[1] - 2), width)
            self.bias = nn.Parameter(torch.zeros(entities))
            nn.init.xavier_normal_(self._entity_embedding.weight)
            nn.init.xavier_normal_(self._relation_embedding.weight)

        if initialization is not None:
            for label, table in [('entity', self._entity_embedding), ('relation', self._relation_embedding)]:
                rule = initialization[label]
                assert rule['method'] in ('uniform_', 'normal_', 'xavier_normal_', 'xavier_uniform_')
                getattr(nn.init, rule['method'])(table.weight, **rule['args'])
        if name == 'conve' and conve_variant == 'lmpnn-libkge-feature800-separate-bias':
            self.relation_bias = nn.Parameter(torch.empty(relations))
            for label, table, bias in [('entity', self._entity_embedding, self.bias), ('relation', self._relation_embedding, self.relation_bias)]:
                rule = initialization[label] if initialization is not None else {'method': 'xavier_normal_', 'args': {'gain': 1.}}
                assert rule['method'] == 'xavier_normal_'
                augmented = torch.empty((table.num_embeddings, width + 1), dtype=table.weight.dtype, device=table.weight.device)
                nn.init.xavier_normal_(augmented, **rule['args'])
                with torch.no_grad():
                    table.weight.copy_(augmented[:, 1:])
                    bias.copy_(augmented[:, 0])

    @property
    def entity_embedding(self):
        return self._entity_embedding.weight

    @property
    def device(self):
        return self.entity_embedding.device

    def get_entity_emb(self, ids):
        value = self._entity_embedding(torch.as_tensor(ids, device=self.device))
        return self.entity_dropout(value) if self.pretraining_mode else value

    def get_relation_emb(self, ids, inv=False):
        ids = torch.as_tensor(ids, device=self.device)
        if inv:
            ids = self.inverse_ids[ids]
        if self.name == 'rescal' and hasattr(self, 'rescal_canonical_ids'):
            forward = self._relation_embedding(self.rescal_canonical_ids[ids])
            transposed = forward.reshape(-1, self.width, self.width).transpose(1, 2).reshape_as(forward)
            forward = torch.where(self.rescal_inverse_flags[ids][..., None], transposed, forward)
        else:
            forward = self._relation_embedding(ids)
        if self.pretraining_mode:
            forward = self.relation_dropout(forward)
        if self.name == 'conve':
            reverse = torch.zeros_like(forward) if self.pretraining_mode else self._relation_embedding(self.inverse_ids[ids])
            return torch.cat((forward, reverse), dim=-1)
        return forward

    def complex_product(self, entity, relation):
        er, ei = entity.chunk(2, dim=-1)
        rr, ri = relation.chunk(2, dim=-1)
        return torch.cat((er * rr - ei * ri, er * ri + ei * rr), dim=-1)

    def conve(self, entity, relation):
        height, width = self.grid
        x = torch.cat((entity.reshape(-1, 1, height, width), relation.reshape(-1, 1, height, width)), dim=2)
        x = self.input_dropout(self.bn0(x))
        x = self.feature_dropout(F.relu(self.bn1(self.conv(x))))
        x = self.hidden_dropout(self.fc(x.flatten(1)))
        return F.relu(self.bn2(x))

    def estimate_tail_emb(self, head, relation):
        if self.name == 'transe':
            return head + relation
        if self.name == 'distmult':
            return head * relation
        if self.name == 'complex':
            return self.complex_product(head, relation)
        if self.name == 'rotate':
            return self.complex_product(head, torch.cat((relation.cos(), relation.sin()), dim=-1))
        if self.name == 'rescal':
            return torch.bmm(head.unsqueeze(1), relation.reshape(-1, self.width, self.width)).squeeze(1)
        return self.conve(head, relation[..., :self.width])

    def estimate_head_emb(self, tail, relation):
        if self.name == 'transe':
            return tail - relation
        if self.name == 'distmult':
            return tail * relation
        if self.name == 'complex':
            real, imaginary = relation.chunk(2, dim=-1)
            return self.complex_product(tail, torch.cat((real, -imaginary), dim=-1))
        if self.name == 'rotate':
            return self.complex_product(tail, torch.cat((relation.cos(), -relation.sin()), dim=-1))
        if self.name == 'rescal':
            return torch.bmm(relation.reshape(-1, self.width, self.width), tail.unsqueeze(-1)).squeeze(-1)
        return self.conve(tail, relation[..., self.width:])

    def pair_scores(self, message, tail):
        if self.name == 'transe':
            return self.margin - (message - tail).norm(p=self.distance_p, dim=-1)
        if self.name == 'rotate':
            real, imaginary = (message - tail).chunk(2, dim=-1)
            return self.margin - torch.stack((real, imaginary), dim=-1).norm(dim=-1).norm(p=self.distance_p, dim=-1)
        return (message * tail).sum(dim=-1)

    def score(self, triples):
        message = self.estimate_tail_emb(self.get_entity_emb(triples[:, 0]), self.get_relation_emb(triples[:, 1]))
        score = self.pair_scores(message, self.get_entity_emb(triples[:, 2]))
        return score + self.bias[triples[:, 2]] if self.name == 'conve' else score

    def all_tail_scores(self, heads, relations, candidate_ids):
        message = self.estimate_tail_emb(self.get_entity_emb(heads), self.get_relation_emb(relations))
        tails = self.get_entity_emb(candidate_ids)
        if self.name in ('transe', 'rotate'):
            score = self.pair_scores(message[:, None, :], tails[None, :, :])
        else:
            score = message @ tails.T
        return score + self.bias[candidate_ids] if self.name == 'conve' else score

    def regularization(self, triples, kind, factor_weights=None, mode='batch_occurrence', reciprocal_relations=False):
        assert mode in ('batch_occurrence', 'whole_table')
        assert kind in ('none', 'l2', 'n3')
        if kind == 'none':
            return self.entity_embedding.new_zeros(())
        factors = [self._entity_embedding(triples[:, 0]), self._relation_embedding(triples[:, 1]), self._entity_embedding(triples[:, 2])] if mode == 'batch_occurrence' else [self.entity_embedding, self._relation_embedding.weight, self.entity_embedding]
        if kind == 'n3' and self.name == 'complex':
            factors = [torch.linalg.vector_norm(torch.stack(x.chunk(2, dim=-1)), dim=0) for x in factors]
        if reciprocal_relations and mode == 'batch_occurrence':
            assert factor_weights is not None
            factors.append(self._relation_embedding(self.inverse_ids[triples[:, 1]]))
        power = 3 if kind == 'n3' else 2
        weights = [1., 1., 1.] if factor_weights is None else [factor_weights['entity'], factor_weights['relation'], factor_weights['entity']]
        if reciprocal_relations and mode == 'batch_occurrence':
            weights.append(factor_weights['relation'])
        if self.name == 'conve' and self.conve_variant == 'lmpnn-libkge-feature800-separate-bias':
            if mode == 'batch_occurrence':
                extra = [self.bias[triples[:, 0]], self.relation_bias[triples[:, 1]], self.bias[triples[:, 2]]]
            else:
                extra = [self.bias, self.relation_bias, self.bias]
            extra_weights = [1., 1., 1.] if factor_weights is None else [factor_weights['entity'], factor_weights['relation'], factor_weights['entity']]
            if reciprocal_relations and mode == 'batch_occurrence':
                extra.append(self.relation_bias[self.inverse_ids[triples[:, 1]]])
                extra_weights.append(factor_weights['relation'])
            factors.extend(extra)
            weights.extend(extra_weights)
        return sum(weight * x.abs().pow(power).sum() for weight, x in zip(weights, factors)) / (len(triples) if mode == 'batch_occurrence' else 1)
