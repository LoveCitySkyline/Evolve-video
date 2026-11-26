# EvolveVideo

**Evidence-guided conditional workflows for budget-constrained multi-shot video generation.**

[![Tests](https://github.com/LoveCitySkyline/Evolve-video/actions/workflows/tests.yml/badge.svg)](https://github.com/LoveCitySkyline/Evolve-video/actions/workflows/tests.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

EvolveVideo adapts generation workflows around a **frozen video backbone**. It
represents generation, frame extraction and composition as a conditioning graph;
uses observed evidence and training experience to propose and select a repair;
and independently audits the candidate against a declared fallback.

This repository accompanies a research manuscript; it does **not** claim CVPR
acceptance. No backbone fine-tuning, Qwen service, proprietary checkpoint, cloud
account or paid model call is required for the offline quick start.

## Quick start (offline)

Python 3.10 or newer is required. Run from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate                  # Windows: .venv\Scripts\activate
python -m pip install -e .
evovideo-paper doctor
evovideo-paper price examples/paper/conditioning_graph.json
evovideo-paper score examples/paper/labels.json
python scripts/reproduce_paper_tables.py --output-dir outputs/paper_tables
python scripts/check_release.py
```

The graph and label examples are **synthetic engineering fixtures**, not research
results. Table replay reads separate historical endpoint records without creating
new visual labels or contacting a model provider.

Media utilities and the complete test suite additionally need FFmpeg and ffprobe
on `PATH`, plus the optional Python dependencies:

```bash
# Ubuntu/Debian: sudo apt-get install ffmpeg
# macOS/Homebrew: brew install ffmpeg
python -m pip install -e '.[video]'
python -m unittest discover -s tests -q
python scripts/check_story_contracts.py
```

## Released components

| Component | Location | Scope |
|---|---|---|
| Graph, execution and cache framework | [`src/evovideo_skill`](src/evovideo_skill) | Historical and current primitives |
| Portable pricing and S/F/U accounting | [`src/evovideo_skill/paper`](src/evovideo_skill/paper) | Offline inspection, no generation |
| Executed routing instructions | [`paper/prompts`](paper/prompts) | Actual TRAIN/heldout C/CG prompts |
| Training experience | [`paper/experience/train160`](paper/experience/train160) | 160 TRAIN histories, including failures and unknowns |
| Frozen gate and scoring functions | [`src/evovideo_skill/paper`](src/evovideo_skill/paper) | Original pure functions with provenance |
| Endpoint snapshots and replay | [`paper/results`](paper/results) | Recompute validation/test tables from archived records |
| Task specifications and splits | [`benchmarks`](benchmarks) | Story350 and VBench-derived Story550 |

Read [method/code correspondence](docs/method.md), [reproduction](docs/reproducibility.md),
[data/licenses](docs/data.md), and [release scope](docs/release_scope.md).

## Workflows and terminology

| Paper-facing name | Historical code name | Operation |
|---|---|---|
| Independent generation (IG) | `direct`, `D` | Generate shots independently from their shot text |
| Final-shot repair (FR) | `repair_goal`, `G` | Replace the final shot using required state and predecessor boundary |
| Frame propagation (FP) | `carry`, `C` | Condition each continuation on the actual predecessor endpoint |
| Propagation + final-shot repair (FP+FR) | `carry_goal`, `CG` | Propagated prefix plus a goal-directed replacement tail |

The released paper-facing controller observes an already acquired FP sequence
and optionally selects its compatible FP+FR tail. This differs from earlier
direct-source allocators and later generative-suffix experiments. Retention costs
no *additional* video request; acquiring/observing that baseline is not free.

## Interpreting results

Complete success, requirement support, paired preference and admission are
different measurements. Unknowns and interrupted stories stay in declared
denominators. Rejected candidates retain their acquisition costs.

The released C-conditioned replay has 2/25 validation and 4/65 test multi-shot
complete successes after admission, matching FP. Test confirmed-requirement
support improves by approximately 1.23 percentage points. It does **not** establish
a complete-success advantage over FP. Runs use one seed and historically exposed
heldout material; they are retrospective analyses, not a new confirmatory test.

## Live inference and legacy code

H3 clients/media utilities are included; authorized compatible services,
checkpoints and their terms are external requirements. Setup and CI do not
deploy a service or resume experiments. Configure credentials via environment
variables and never commit them. See [backend setup](docs/backend.md).

Original configs, runners, verifier adapters and `docs_*.md` remain for historical
compatibility. Their old verifier defaults are **not** the paper protocol. The
[legacy README](docs/README_legacy.md) is archived; start with the public interfaces
above. Synthetic smoke gains are not empirical video-quality evidence.

## Citation, license and contributions

[CITATION.cff](CITATION.cff) identifies this software release. Paper bibliographic
metadata will be added when public; no DOI or acceptance claim is fabricated.
Read [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

Original project code is [Apache-2.0](LICENSE). Third-party model, data and media
terms remain separate: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
