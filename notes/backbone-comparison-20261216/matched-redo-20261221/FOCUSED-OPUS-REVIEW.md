**Verdict: the code fix is correct, but two cheap items must be fixed before bounded H100 qualification.** I found no defect in the canonical-row view, the compact RESCAL operator or pause/resume. Both remaining items are evidence and bookkeeping, not code.

### Must-fix (cheap, before qualification)

1. **The pause/resume evidence was produced before the last `run.py` edit.** `CANONICAL-DRIVER-RESUME-CHECK.json` was written at 10:23:24, but `run.py` was last modified at 10:23:43. The held configs and `CANONICAL-FROZEN-SOURCES.json` (10:25:18) pin the later `run.py`. Rerun `check_source_driver.py` against the pinned sources and record those source hashes in its output. All other evidence is newer than the code it checks; all 29 `source_hashes` in every held-03 config match the current files.
2. **`SOURCE-RECIPE-PLAN.md:7` is out of date and contradicts `:39`.** Line 7 still gives the old update counts (2,061,750 / 8,246,750 / 1,031,000) and partial final batches (338/82). The correct numbers are 1,031,000 / 4,123,500 / 515,500 updates, and partial final batches of 169 (RESCAL), 41 (TransE/RotatE) and 681 (DistMult/ConvE). The plan is the review packet, so it should not contradict itself before root admission.

### Verified correct

- **Named-role view.** `matched_controls.py:112-129` picks forward roles by the `inverse:` name prefix via `reciprocal_ids`, never by numeric parity. On real data it keeps 2,111,145 of 4,222,290 rows, with 312 forward roles.
- **Mirrored multiset and digests.** `canonical_view_record` (`:132-157`):
  - checks that the inverse-transformed forward rows equal the stored inverse rows exactly, including multiplicities;
  - finds zero duplicate forward rows.
  
  The audit's index digest (926ee0fa…) matches `INDEPENDENT-CANONICAL-GRAPH-CHECK.json` (bound to graph af68a9a3…). The configs' `canonical_view` equals the audit exactly.
  
  At startup, `run.py:194-207` rebuilds the view and checks its digests against the config, but it does not repeat the multiset proof. That proof is bound transitively instead: `verified()` hashes `triples.npy` and `vocabulary.json` through the graph's `COMPLETE.json`. This is acceptable; disclose it.
- **No duplicated direction.**
  - Each forward row trains both directions once.
  - For the reciprocal models, the head slot is scored as the tail of `inverse_ids[r]` (`pretrain_objectives.py`).
  - For RESCAL, the head direction uses R·t (`backbones.py:150`).
  - The source's asymmetric negative counts are restored (TransE 61/192 and so on).
  - The weighted inverse-relation penalty is charged once per fact (`backbones.py:183-189`).
  - The arithmetic holds: 250 × 2,111,145 × 2 = 1,055,572,500, and the per-epoch step counts are ceilings that match the manifest.
- **Compact RESCAL.** There are 312 matrices. Inverse roles map to the transpose through `torch.where` (`backbones.py:100-103`). The synthetic check confirms the transpose is exact and that the gradient reaches the compact rows. At query time CLMPT calls `estimate_head_emb(t, R)`, giving R·t, and `get_rel_emb(inv=True)`, giving Rᵀ (`official-clmpt.py:66-70,146`). Both agree with the tied meaning.
- **Pause/resume.**
  - The order generator state, `order` and `position` are saved and restored, and included in the full-state proof (`run.py:265-303`).
  - The canonical index is rebuilt deterministically on each start.
- **ConvE bias source-fidelity change.**
  - One Xavier draw on an (n, 801) table is split into column 0 (bias) and 800 feature columns, for both entities and relations (`backbones.py:73-82`).
  - The weighted L3 penalty covers the entity biases for h and t, the relation bias and the inverse-relation bias, each divided by B. The synthetic check confirms this.
  - The penalty weights are the source weights divided by 3 (DistMult/ConvE) or 2 (RotatE), as the plan states.
  - The query batch-norm label `…-no-affine` is fixed (`run.py:122`; ConvE query config).

### Disclose (not blocking)

1. **The real pause/resume check covers only TransE, and only a single-batch epoch** (37 rows, batch 128). In the H100 qualification, include a mid-epoch pause and resume for RESCAL (compact buffers and Adam state) and ConvE (bias parameters and BN running statistics).
2. **`relation_bias` is never used in scoring, only initialized and penalized.** This matches the source: LibKGE ConvE ignores the relation's first coordinate. The Xavier spread comes from the 801-column shape (the 800-width adaptation).
3. **The ConvE bias is left out of the cosine representation used for queries** (already in the plan).
4. **The RESCAL storage estimate is conservative.** "7.1 GB per full state" predates the compact table; it should now be about 4.7 GB.
5. **Small inefficiency.** RESCAL builds the transposed matrix for every lookup, even though pretraining only uses forward roles. This costs memory and time but does not affect correctness; the H100 timing will show it.
6. **Guard, not a current bug.** A compact RESCAL model would index outside its table if it ever had a regularizer, because `_relation_embedding(triples[:,1])` uses the full relation ids. Its config uses `none`, so this does not trigger now.
7. **Orphaned initializer draws.** The `initialization` rule draws ConvE's 800-column tables before the 801-column draw overwrites them. The random draws are wasted; the resulting values are unaffected.

Once items 1–2 are done, the configs still need to go through root admission with `source_recipe_reviewed=true`. Initializer pinning remains a separate step after pretraining.

I made no repository edits and ran no git, training or TEST access. The only file I wrote is the plan note at `~/.claude/plans/read-only-focused-followup-to-noble-key.md`.
