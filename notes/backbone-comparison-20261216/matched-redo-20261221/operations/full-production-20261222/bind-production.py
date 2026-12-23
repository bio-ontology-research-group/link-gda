"""Bind independently accepted operational signal proof to a production manifest."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--admission-manifest', required=True, type=Path)
    parser.add_argument('--signal-spec', required=True, type=Path)
    parser.add_argument('--signal-receipt', required=True, type=Path)
    parser.add_argument('--independent-review', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    assert not args.output.exists()
    manifest = json.loads(args.admission_manifest.read_text())
    spec = json.loads(args.signal_spec.read_text())
    receipt = json.loads(args.signal_receipt.read_text())
    review = json.loads(args.independent_review.read_text())
    assert spec['manifest_sha256'] == sha(args.admission_manifest)
    assert receipt['spec_sha256'] == sha(args.signal_spec)
    assert receipt['passed'] is True and receipt['scheduler_TERM_delivered'] is True
    assert receipt['full_state_exact'] is True and receipt['rng_exact'] is True
    assert review['passed'] is True and review['signal_qualification_receipt_sha256'] == sha(args.signal_receipt)
    manifest.update(planning_only=False, authorized_execution=True, signal_qualification_accepted=True,
        signal_qualification_receipt=str(args.signal_receipt.resolve()), signal_qualification_receipt_sha256=sha(args.signal_receipt),
        signal_independent_review=str(args.independent_review.resolve()), signal_independent_review_sha256=sha(args.independent_review))
    manifest['remaining_release_gates'] = ['root exact production manifest GO; fresh admission checks execute before each owned allocation']
    args.output.write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'production_manifest_sha256': sha(args.output), 'root_GO_required': True, 'configs_unchanged': {unit['id']: unit['config_sha256'] for unit in manifest['units']}}))


if __name__ == '__main__':
    main()
