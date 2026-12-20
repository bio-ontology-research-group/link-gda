"""Shared/full13 CLMPT with source-pinned aggregation and alternative messages."""
import sys
from pathlib import Path
import torch
from torch import nn

SUITE = Path(__file__).resolve().parents[1] / 'clmpt_suite' / 'query' / 'code'
sys.path.insert(0, str(SUITE))
from original_model import official_classes
from model import SuiteQueryModel
from backbones import Backbone


class BackboneQueryModel(SuiteQueryModel):
    def __init__(self, specification, state, hp_ids, device='cuda', temperature=.05):
        nn.Module.__init__(self)
        self.nbp = Backbone(**specification)
        self.nbp.load_state_dict(state, strict=True)
        self.num_entities, self.num_relations = self.nbp.num_entities, self.nbp.num_relations
        assert self.nbp.width == 800
        _, layer = official_classes()
        self.layer = layer(2048, self.nbp, layers=2, agg_func='mean', pre_norm=True)
        self.encoder, self.temperature = 'shared', temperature
        self.allowed_hp_ids = set(map(int, hp_ids))
        self.device = device
        self.to(device)
        self.train(True)

    def train(self, mode=True):
        super().train(mode)
        if self.nbp.name == 'conve':
            self.nbp.bn0.eval()
            self.nbp.bn1.eval()
            self.nbp.bn2.eval()
        return self
