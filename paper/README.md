# Paper-facing artifacts

The entry point for table replay is `scripts/reproduce_paper_tables.py`.
See `docs/reproducibility.md` before a new experiment.

- `prompts/`: the actually executed TRAIN-OOF and heldout C/CG policy text.
- `experience/train160/`: actual used TRAIN histories, compact atoms and hashes;
  heldout labels are absent. Preserve whole-fold exclusion for OOF queries.
- `results/`: archived endpoint labels/costs and raw/admitted result snapshots.
  These files are evaluation-only and must not enter the routing context.
- `artifact-provenance.json`: original and released hashes, with storage-path
  redaction documented. This is identity provenance, not proof of visual truth.
- The original six producer-contract tests are in normal
  `tests/test_paper_producer_contract.py`, with only their import path adapted.

The pure gate, producer validator and original aggregation functions are in
`src/evovideo_skill/paper`. Portable release adapters do not replace a previously
sealed experiment runtime. Results here refer to the C-conditioned existing-bank
analysis, not every policy iteration in this project. Negative results and
historical exposure are disclosed in `docs/release_scope.md`.

`results/story350_available_snapshot.json` and `paper.story350_policy` preserve
the historical Story350 available-subset analysis separately. Its pairwise
preference endpoint is not Story550 complete success and is not pooled with it.
