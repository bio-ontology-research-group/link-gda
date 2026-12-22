"""Patient variant ranks with source max-gene mapping and explicit missing-target misses."""
import statistics
import numpy as np


POLICY = 'miss_zero_hits_zero_RR_mean_rank_recoverable_only'


def aggregate(ranks):
    ranks = np.asarray(ranks, dtype=np.float64)
    assert len(ranks) and np.isfinite(ranks).all() and np.all(ranks >= 1)
    return {'hits@1': float(np.mean(ranks <= 1)), 'hits@10': float(np.mean(ranks <= 10)), 'mrr': float(np.mean(1 / ranks)), 'mr': float(np.mean(ranks))}


def rank_patient(gene_scores, candidate_ids, patient):
    """Use existing variant max-gene/median-MS mapping; absent causal variants have no rank."""
    values = np.asarray(gene_scores)
    assert values.shape == (len(candidate_ids),) and np.isfinite(values).all()
    columns = {int(gene): index for index, gene in enumerate(candidate_ids)}
    assert len(columns) == len(candidate_ids)
    variants = patient['variants']
    assert variants
    keys = [tuple(row['key']) for row in variants]
    assert len(set(keys)) == len(keys)
    scores = []
    for row in variants:
        found = [float(values[columns[gene]]) for gene in row['gene_ids'] if gene in columns]
        scores.append(max(found) if found else None)
    known = [value for value in scores if value is not None]
    fill = statistics.median(known) if known else 0.0
    missing = sum(value is None for value in scores)
    scores = np.asarray([fill if value is None else value for value in scores], dtype=np.float64)
    lo, hi = float(scores.min()), float(scores.max())
    scores = np.zeros_like(scores) if hi == lo else (scores - lo) / (hi - lo)
    target = tuple(patient['causal_key'])
    if target not in keys:
        return {'rank': None, 'reciprocal_rank': 0.0, 'hits@1': False, 'hits@10': False, 'present': False, 'pool_size': len(keys), 'unscored_variants': missing, 'reason': 'absent_causal_variant_counted_as_miss'}
    score = scores[keys.index(target)]
    rank = 1 + int(np.count_nonzero(scores > score)) + (int(np.count_nonzero(scores == score)) - 1) / 2
    return {'rank': rank, 'reciprocal_rank': 1 / rank, 'hits@1': rank <= 1, 'hits@10': rank <= 10, 'present': True, 'pool_size': len(keys), 'unscored_variants': missing, 'reason': ''}


def summarize(records):
    """All-patient Hits/RR; mean rank only among patients whose target is recoverable."""
    recoverable = [row['rank'] for row in records if row['present']]
    assert records and recoverable
    panel = aggregate(recoverable)
    overall = {'hits@1': float(np.mean([row['hits@1'] for row in records])), 'hits@10': float(np.mean([row['hits@10'] for row in records])), 'mrr': float(np.mean([row['reciprocal_rank'] for row in records])), 'mr': panel['mr']}
    return {'patients': len(records), 'recoverable_patients': len(recoverable), 'missing_targets': len(records) - len(recoverable), 'recoverable_ranking_panel': panel, 'end_to_end': overall, 'mean_rank_scope': 'recoverable_patients_only'}


def measure(scores, bank):
    """Retain every frozen validation patient, with approved zero-RR/Hits misses."""
    assert bank.get('absent_causal_policy') == POLICY
    patients = bank['patient_validation_candidates']
    assert len(patients) == len(scores) == len(bank['validation']) == 447
    assert [row['case_id'] for row in patients] == [row['case_id'] for row in bank['validation']]
    records = [dict(rank_patient(values, bank['candidate_ids'], patient), case_id=patient['case_id'], stratum=patient['stratum']) for values, patient in zip(scores, patients)]
    summary = summarize(records)
    assert summary['recoverable_patients'] == 434 and summary['missing_targets'] == 13
    result = {'queries': len(records), 'associations': len(records), 'answer_micro': summary['end_to_end'], 'query_macro': dict(summary['end_to_end']), 'ranks': [row['rank'] for row in records], 'ranking_unit': 'causal_variant_per_patient', 'panels': summary, 'absent_causal_policy': POLICY, 'selection_scope': 'all447 Hits/RR and recoverable434 mean rank; equivalent checkpoint ordering to recoverable panel', 'unscored_variants': sum(row['unscored_variants'] for row in records), 'records': records}
    for label in ('known_gene', 'novel_gene'):
        selected = [row for row in records if row['stratum'] == label]
        result[label] = summarize(selected) if selected else {'patients': 0}
    return result


def metrics_for(arrays, answers, bank, seen):
    """LOO acts per gene across all VAL profiles before patient-specific max-gene mapping."""
    from metrics import calibrate
    result = {}
    for control, key in (('real', 'validation_real'), ('shuffled', 'validation_shuffled'), ('empty', 'validation_empty')):
        result[control] = {'raw': measure(arrays[key], bank)}
        if control != 'empty':
            result[control]['calibrated'] = measure(calibrate(arrays[key]), bank)
    return result
