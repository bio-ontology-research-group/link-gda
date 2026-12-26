"""Export frozen query forward scores and equal-case TRAIN population moments."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8388608), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--approval', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    begun = time.monotonic()
    config = json.loads(args.config.read_text())
    approval = json.loads(args.approval.read_text())
    identity = {'config_sha256': sha(args.config), 'source_sha256': sha(__file__)}
    assert approval['root_GO'] is True
    assert all(approval[key] == value for key, value in identity.items())
    assert config['training'] is False and config['metrics'] is False
    assert {'torch': torch.__version__, 'numpy': np.__version__, 'cuda': torch.version.cuda} == config['runtime']
    assert config['chunk_size'] == 32 and config['maximum_seconds'] == 9600
    for item in config['inputs'].values():
        assert sha(item['path']) == item['sha256'], item['path']
    for path, digest in config['source_hashes'].items():
        assert sha(path) == digest, path
    if args.resume:
        assert json.loads((args.out / 'IDENTITY.json').read_text()) == identity
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        write(args.out / 'IDENTITY.json', identity)
    assert not (args.out / 'COMPLETE.json').exists()
    sys.path.insert(0, config['query_source_dir'])
    from train import build_model, pin_numerics
    from evaluate import score_cases
    pin_numerics()
    bank = json.loads(Path(config['inputs']['bank']['path']).read_text())
    production = json.loads(Path(config['inputs']['production_config']['path']).read_text())
    data = json.loads(Path(config['inputs']['inference_rows']['path']).read_text())
    assert set(data['splits']) == {'TRAIN', 'VAL', 'TEST'}
    assert [len(data['splits'][key]) for key in ('TRAIN', 'VAL', 'TEST')] == [2450, 447, 920]
    groups = [{row['case_id'] for row in data['splits'][key]} for key in ('TRAIN', 'VAL', 'TEST')]
    assert all(len(group) == count for group, count in zip(groups, (2450, 447, 920)))
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    assert data['splits']['TRAIN'] == bank['reference_cases']
    assert data['splits']['VAL'] == [{'case_id': row['case_id'], 'hp_ids': row['hp_ids']} for row in bank['validation']]
    bank['candidate_ids'] = data['candidate_ids']
    assert len(bank['candidate_ids']) == len(set(bank['candidate_ids'])) == 909
    assert all(set(row['hp_ids']) <= set(bank['hp_ids']) and row['hp_ids'] for rows in data['splits'].values() for row in rows)
    model = build_model(production, bank)
    outputs = {}
    for head in ('raw500', 'cal1000'):
        item = config['inputs'][head]
        saved = torch.load(item['path'], map_location='cpu', weights_only=False)
        assert saved['step'] == {'raw500': 500, 'cal1000': 1000}[head]
        state = dict(saved['model'])
        for alias, original in saved['aliases'].items():
            assert alias not in state and original in state
            state[alias] = state[original]
        model.load_state_dict(state, strict=True)
        model.eval()
        del saved, state
        arrays = {}
        for split, rows in data['splits'].items():
            blocks = []
            for begin in range(0, len(rows), 32):
                end = min(begin + 32, len(rows))
                stem = args.out / (head + '-' + split + '-%04d-%04d' % (begin, end))
                archive, receipt = stem.with_suffix('.npz'), stem.with_suffix('.json')
                if receipt.exists():
                    committed = json.loads(receipt.read_text())
                    assert committed['identity'] == identity and committed['sha256'] == sha(archive)
                    with np.load(archive, allow_pickle=False) as value:
                        assert value['cases'].tolist() == [row['case_id'] for row in rows[begin:end]]
                        assert value['genes'].tolist() == data['candidate_ids']
                        scores = value['raw']
                else:
                    if time.monotonic() - begun >= 9600:
                        raise SystemExit(75)
                    if archive.exists():
                        archive.rename(archive.with_name(archive.name + '.incomplete-' + str(time.time_ns())))
                    _, scores = score_cases(model, rows[begin:end], bank, chunk_size=32)
                    temporary = archive.with_suffix('.tmp.npz')
                    np.savez_compressed(temporary, raw=scores, genes=data['candidate_ids'], cases=[row['case_id'] for row in rows[begin:end]])
                    temporary.replace(archive)
                    write(receipt, {'identity': identity, 'sha256': sha(archive), 'head': head, 'split': split, 'begin': begin, 'end': end})
                assert scores.shape == (end - begin, 909) and np.isfinite(scores).all()
                blocks.append(scores)
                write(args.out / 'progress.json', {'identity': identity, 'head': head, 'split': split, 'completed_cases': end, 'elapsed_seconds': time.monotonic() - begun})
            arrays[split] = np.concatenate(blocks)
        reference = arrays['TRAIN'].astype(np.float64)
        mean, std = reference.mean(axis=0), reference.std(axis=0, ddof=0)
        archive = args.out / (head + '-scores.npz')
        if archive.exists():
            archive.rename(archive.with_name(archive.name + '.incomplete-' + str(time.time_ns())))
        np.savez_compressed(archive, reference=reference, reference_cases=[row['case_id'] for row in data['splits']['TRAIN']], mean=mean, std=std, genes=data['candidate_ids'], gene_names=data['candidate_genes'], val_raw=arrays['VAL'], val_fixedTRAIN=(arrays['VAL'].astype(np.float64) - mean) / (std + 1e-12), val_cases=[row['case_id'] for row in data['splits']['VAL']], test_raw=arrays['TEST'], test_fixedTRAIN=(arrays['TEST'].astype(np.float64) - mean) / (std + 1e-12), test_cases=[row['case_id'] for row in data['splits']['TEST']])
        outputs[archive.name] = sha(archive)
    write(args.out / 'COMPLETE.json', {'identity': identity, 'files': outputs, 'training': False, 'metrics': False, 'epsilon': 1e-12, 'ddof': 0, 'seconds': time.monotonic() - begun})


if __name__ == '__main__':
    main()
