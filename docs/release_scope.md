# Scope and limitations

This release organizes existing code and actual C-conditioned C/CG artifacts.
It creates no new generation or labels, alters no frozen result, and starts no
old worker, Qwen verifier or recurring monitor.

| Analysis | Release coverage | Interpretation |
|---|---|---|
| Graph/planner/media/client | Source and tests | Engineering contracts, not visual accuracy |
| Story350 | Tasks, historical pure policy and available-subset snapshot | Separate split/evaluation history; paired preference, not strict success |
| TRAIN160 experience | Actual used atoms and full histories | Includes positive, negative and unknown supervision |
| TRAIN48 C/CG | RAW aggregate | OOF development; independent admission unmeasured |
| VAL50 / TEST150 C/CG | Per-case endpoints, snapshots, table replay | Retrospective exposed-heldout, seed42 |
| Generative suffix / later overlays | Separate historical variants | Not substituted into released C/CG results |
| Four-minute local repair | Outside these tables | Local preference did not establish admitted whole-video success |

Admitted complete success matches FP at 2/25 validation and 4/65 test multi-shot
stories. Test confirmed requirement support increases about 1.23 percentage
points; this is not a complete-success advantage. Unknowns, coverage, logical
acquisition costs and actual new acquisitions remain separate. Selected tail
costs persist on rejection. Identification bounds are not confidence intervals.

Historical adapters/configs include optional Qwen/Gemini interfaces. They are
archival code, not the GPT-6.1-sol/high paper workflow; no quick-start command
enables them. Hosted-model substitutions require explicit provenance and a new
freeze. Single-seed sampling, historical exposure and imperfect model judgments
limit claims. Hashes establish identity, not visual validity or human agreement.
