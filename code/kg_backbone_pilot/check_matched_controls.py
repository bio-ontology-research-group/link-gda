"""Synthetic checks of original factor/order RNG and shared-layer controls."""
import argparse
import importlib.util
import json
from pathlib import Path
import torch
from matched_controls import reference_factor_controls, reference_query_controls, install_shared_layer, graph_generator
from query_model import official_classes
from backbones import Backbone


def check(source):
    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location('frozen_complex_reference', source)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    before = torch.get_rng_state().clone()
    controls = reference_factor_controls(17, 4, width=24)
    assert torch.equal(before, torch.get_rng_state())
    torch.manual_seed(0)
    model = original.ComplEx(17, 4, rank=12, init_size=.001)
    assert torch.equal(model.embeddings[0].weight, controls['entity'])
    assert torch.equal(model.embeddings[1].weight, controls['relation_vector'])
    assert torch.equal(torch.get_rng_state(), controls['order_rng'])
    order = graph_generator(controls['order_rng'])
    for _ in range(3):
        assert torch.equal(torch.randperm(37), torch.randperm(37, generator=order))
    common = reference_query_controls(17, 4)
    Complex, Layer = official_classes()
    torch.manual_seed(0)
    reference = Complex(17, 4, 400, device='cpu')
    layer = Layer(2048, reference, layers=2, agg_func='mean', pre_norm=True)
    assert torch.equal(torch.get_rng_state(), common['cpu_rng'])
    for key, value in common['shared_layer'].items():
        assert torch.equal(value, layer.state_dict()[key])
    alternative = Backbone('rescal', 17, 4, width=800, inverse_ids=[1, 0, 3, 2], rescal_canonical_ids=[0, 0, 1, 1], rescal_inverse_flags=[False, True, False, True])
    changed = Layer(2048, alternative, layers=2, agg_func='mean', pre_norm=True)
    install_shared_layer(changed, common['shared_layer'])
    for key, value in common['shared_layer'].items():
        assert torch.equal(value, changed.state_dict()[key])
    return {'synthetic_cpu_only': True, 'original_factor_values_exact': True, 'three_epoch_order_rng_exact': True,
            'common_shared_layer_values_exact': True, 'post_constructor_cpu_rng_exact': True, 'shared_tensors': len(common['shared_layer'])}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--original-complex', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = check(args.original_complex)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
