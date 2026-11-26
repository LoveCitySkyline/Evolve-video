# Method and code correspondence

EvolveVideo adapts inference workflows around a frozen video backbone. It does
not fine-tune that backbone. Lightweight routing fits and experience consolidation
in historical variants are distinct from backbone training.

```mermaid
flowchart LR
  T[Task and requirements] --> G[Conditioning graph]
  G --> B[Acquire and observe baseline]
  M[TRAIN-only experience] --> R[Route proposal]
  B --> R
  R --> P[Price dependency closure]
  P --> C[Compatible candidate]
  C --> A[Masked admission]
  B --> A
  A --> F[Candidate or fallback]
  F --> J[Separate masked final assessment]
```

## Dependencies and acquisition

Generation nodes bind model, seed, prompt and conditioning inputs. Extraction and
composition are explicit operations. Changing a middle-shot image can invalidate
every dependent continuation. A filename or semantically similar frame does not
establish reuse. `paper.protocol.price_graph` demonstrates recursive identities
and exact cache-aware closure pricing; it is a planner, not a dispatcher.
Historical execution lives in `graph_executor.py`, `conditioning_workspace.py`,
`conditioning_cache.py` and the H3 client/media modules.

## Experience and route selection

The actual C-conditioned prompts are in `paper/prompts`. They require original
task requirements, current FP observations and TRAIN experience, including
beneficial, adverse and uncertain analogues. For OOF development, the query and
all same-fold histories must be excluded. Heldout labels, candidate final grades
and admission outcomes are not routing inputs.

The historical model declaration is `gpt-6.1-sol` with high reasoning. This does
not imply any public API account exposes that exact ID. New runs need an
authorized inference adapter, an exact model/version record and a fresh freeze.
No hidden substitute inference client is supplied here.

## Admission and final measurement

`paper.frozen_admission` contains the original pure relative gate: material
preference, severe new failure, decisive uncertainty, written tradeoff coverage
and budget remain separate. Its historical `direct` field denotes the declared
fallback, which is FP in the C/CG experiment, not IG. Admission is not full success.

`paper.frozen_aggregate` retains original formulas. A story is S only if every
critical requirement is S, F if any is F, otherwise U. Missing/terminal endpoints
stay in the denominator. Support bounds are identification bounds, not confidence
intervals. Fixed frames cannot establish continuous motion or audio.

Source diagnosis, routing, paired admission and final assessment use distinct
roles and actual input allowlists. Keep identity maps private; seal raw reviews
before decoding. A separate process or a recorded read is not proof of blindness,
semantic attention or visual correctness. Do not reuse a final label across
different endpoints or evidence protocols.
