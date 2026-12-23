"""Extend frozen INDIGENA TRAIN references without training or TEST readout."""

import argparse
import ast
import collections
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch as th


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            value.update(block)
    return value.hexdigest()


def pairs(path, first):
    result = collections.defaultdict(list)
    with Path(path).open() as stream:
        for row in csv.DictReader(stream):
            result[row[first]].append(row["Phenotype"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--approval", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--max-seconds", type=float, default=540)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    started = time.monotonic()
    config = json.loads(args.config.read_text())
    approval = json.loads(args.approval.read_text())
    if approval.get("root_GO") is not True or approval.get("config_sha256") != sha(args.config) or approval.get("source_sha256") != sha(Path(__file__)):
        raise ValueError("Exact reviewed configuration/source GO required")
    for item in config["inputs"].values():
        if sha(item["path"]) != item["sha256"]:
            raise ValueError(f"Input identity changed: {item['path']}")
    paths = {name: Path(item["path"]) for name, item in config["inputs"].items()}
    with paths["train"].open() as stream:
        train = sorted(row["Case"] for row in csv.DictReader(stream))
    if len(train) != len(set(train)) or len(train) != 2450:
        raise ValueError("Expected2450distinct TRAIN profiles")
    genes = sorted("http://mowl.borg/" + gene for gene in json.loads(paths["candidate_coverage"].read_text())["all_candidate_gene_ids"])
    old_cases = paths["saved_cases"].read_text().splitlines()
    old_genes = paths["saved_genes"].read_text().splitlines()
    old_index = {gene: index for index, gene in enumerate(old_genes)}
    old = np.load(paths["saved_scores"], mmap_mode="r", allow_pickle=False)
    if old_cases[:2450] != train or old.shape != (3817, 1905):
        raise ValueError("Saved TRAIN matrix identity mismatch")
    gp, cp = pairs(paths["gene_phenotypes"], "Gene"), pairs(paths["case_phenotypes"], "Case")
    reuse = [gene for gene in genes if gene in old_index]
    novel = [gene for gene in genes if gene not in old_index and gp.get(gene)]
    zeros = [gene for gene in genes if gene not in old_index and not gp.get(gene)]
    if (len(genes), len(reuse), len(novel), len(zeros)) != (911, 600, 193, 118):
        raise ValueError("Frozen candidate/reference partition changed")
    source = paths["bma_source"].read_text()
    node = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == "build_bma_matrix")
    namespace = {"th": th}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(paths["bma_source"]), "exec"), namespace)
    score = namespace["build_bma_matrix"]
    th.set_num_threads(4)
    th.set_float32_matmul_precision("highest")
    device = th.device(args.device)
    iris, vectors = [], []
    with paths["embeddings"].open() as stream:
        for line in stream:
            iri, values = line.rstrip("\n").split("\t", 1)
            iris.append(iri)
            vectors.append([float(value) for value in values.split(",")])
    emb = th.tensor(vectors, dtype=th.float32, device=device)
    e2i = {iri: index for index, iri in enumerate(iris)}
    del vectors
    overlap = sorted(gene for gene in reuse if gp.get(gene))[:20]
    with th.no_grad():
        block = score(emb, e2i, overlap, train[:16], gp, cp, device).T.cpu().numpy()
    expected = old[:16, [old_index[gene] for gene in overlap]]
    qualification = dict(cases=16, genes=20, atol=1e-6, rtol=1e-6,
                         max_absolute_difference=float(np.max(np.abs(block - expected))),
                         passed=bool(np.allclose(block, expected, atol=1e-6, rtol=1e-6)),
                         source_function_sha256=hashlib.sha256(ast.get_source_segment(source, node).encode()).hexdigest())
    if args.resume:
        saved = json.loads((args.out / "progress.json").read_text())
        if saved["config_sha256"] != sha(args.config) or saved["source_sha256"] != sha(Path(__file__)):
            raise ValueError("Resume identity changed")
    else:
        args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "qualification.json").write_text(json.dumps(qualification, indent=2) + "\n")
    if not qualification["passed"]:
        raise ValueError("Frozen source/saved TRAIN score parity failed")
    if args.pilot:
        (args.out / "PILOT.json").write_text(json.dumps(dict(qualification=qualification, seconds=time.monotonic() - started,
            inputs=config["inputs"], torch=th.__version__, device=str(device), metrics_computed=False), indent=2) + "\n")
        return
    identity = dict(config_sha256=sha(args.config), source_sha256=sha(Path(__file__)))
    if args.resume:
        done = saved["completed_cases"]
        new = np.lib.format.open_memmap(args.out / "new-reference.npy", mode="r+")
    else:
        done = 0
        new = np.lib.format.open_memmap(args.out / "new-reference.npy", mode="w+", shape=(2450, 193), dtype=np.float32)
    if new.shape != (2450, 193) or not isinstance(done, int) or done not in list(range(0, 2450, 128)) + [2450]:
        raise ValueError("Invalid resumed reference shape/progress")
    if not args.resume:
        (args.out / "progress.json").write_text(json.dumps(dict(identity, completed_cases=0)) + "\n")
    for begin in range(done, 2450, 128):
        if time.monotonic() - started >= args.max_seconds:
            raise SystemExit(75)
        end = min(begin + 128, 2450)
        with th.no_grad():
            new[begin:end] = score(emb, e2i, novel, train[begin:end], gp, cp, device).T.cpu().numpy()
        if not np.isfinite(new[begin:end]).all():
            raise ValueError("Nonfinite reference scores")
        new.flush()
        temporary = args.out / "progress.tmp"
        temporary.write_text(json.dumps(dict(identity, completed_cases=end)) + "\n")
        temporary.replace(args.out / "progress.json")
        print(json.dumps(dict(completed_cases=end, total_cases=2450, seconds=time.monotonic() - started)), flush=True)
    reference = np.zeros((2450, 911), dtype=np.float32)
    columns = {gene: index for index, gene in enumerate(genes)}
    for gene in reuse:
        reference[:, columns[gene]] = old[:2450, old_index[gene]]
    for index, gene in enumerate(novel):
        reference[:, columns[gene]] = new[:, index]
    if not np.isfinite(reference).all():
        raise ValueError("Nonfinite assembled TRAIN panel")
    values = reference.astype(np.float64)
    np.savez_compressed(args.out / "reference.npz", reference=reference, reference_cases=train, genes=genes,
                        mean=values.mean(0), std=values.std(0, ddof=0))
    report = dict(identity, reference_sha256=sha(args.out / "reference.npz"), training_cases=2450,
                  genes=911, reused_columns=600, new_annotated_columns=193, new_zero_columns=118,
                  qualification=qualification, seconds=time.monotonic() - started,
                  no_VAL_or_TEST_scores_read=True, metrics_computed=False,
                  torch=th.__version__, device=str(device))
    (args.out / "COMPLETE.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
