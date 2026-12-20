"""Small CPU full-state continuation checks using the pilot checkpoint helpers."""
import argparse
import copy
import json
from pathlib import Path
import tempfile
import numpy as np
import torch
from backbones import Backbone, NAMES
from run import atomic_checkpoint, random_state, restore_random
from state_compare import compare


def run():
    torch.set_num_threads(1)
    records = []
    for name in NAMES:
        torch.manual_seed(0)
        np.random.seed(0)
        model = Backbone(name, 7, 4, width=24, inverse_ids=[1, 0, 3, 2], conve_shape=4)
        optimizer = torch.optim.Adagrad(model.parameters(), lr=.1)
        def update():
            triples = torch.tensor([[0, 0, 1], [2, 1, 3], [4, 2, 5]])
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model.all_tail_scores(triples[:, 0], triples[:, 1], torch.arange(7)), triples[:, 2])
            loss.backward()
            optimizer.step()
        update()
        saved = {'model': copy.deepcopy(model.state_dict()), 'optimizer': copy.deepcopy(optimizer.state_dict()), 'rng': random_state()}
        with tempfile.TemporaryDirectory(prefix='kg-backbone-resume-') as directory:
            path = Path(directory) / 'state.pt'
            atomic_checkpoint(path, saved)
            update()
            expected = {'model': copy.deepcopy(model.state_dict()), 'optimizer': copy.deepcopy(optimizer.state_dict()), 'rng': random_state()}
            loaded = torch.load(path, weights_only=False)
            model.load_state_dict(loaded['model'], strict=True)
            optimizer.load_state_dict(loaded['optimizer'])
            restore_random(loaded['rng'])
            update()
            actual = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'rng': random_state()}
            assert compare(expected, actual)['exact']
        records.append({'backbone': name, 'one_update_continuation_exact': True, 'optimizer_buffers_rng_exact': True})
    return {'synthetic_only': True, 'checks': records}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = run()
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
