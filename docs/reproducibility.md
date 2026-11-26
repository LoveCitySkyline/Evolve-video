# Reproduction guide

## Reproduction levels

1. **Offline engineering:** graph identities, closure pricing, S/F/U aggregation,
   source contracts, mocked providers, cache and media timing.
2. **Archived replay:** recompute tables from released historical endpoint
   records; compare against the archived aggregate. No new video or visual labels.
3. **New experiment:** separately provision a compatible authorized video service,
   source assets, model access and independent actual reviews. Those services,
   proprietary weights and generated videos are not bundled. Hosted decisions
   and outputs are not guaranteed byte-identical on rerun.

## Setup and checks

Use Python 3.10-3.12 in an isolated virtual environment. `pip install -e .`
supports portable offline inspection. `pip install -e '.[video]'` adds NumPy and
OpenCV. Install FFmpeg >= 6 and ffprobe separately for media tests. `evovideo-paper doctor`
reports availability without installing anything.

```bash
python scripts/check_release.py
python -m unittest discover -s tests -p 'test_paper_*.py' -q
python scripts/reproduce_paper_tables.py --output-dir outputs/paper_tables
python -m unittest discover -s tests -q
python scripts/check_story_contracts.py
```

Table replay refuses to overwrite its output directory. It recomputes S/F/U and
support from per-category counts for all 50 validation / 150 test tasks and
their 25 / 65 multi-shot subsets, retaining four terminal test stories as U.
Raw and admitted selections are separate. TRAIN48 raw OOF is a development
diagnostic; independent TRAIN admission remains unmeasured.

## Leakage and provenance

`paper/experience/train160/manifest.json` binds every memory file by checksum.
The histories contain TRAIN supervision only; compact atoms preserve positive,
negative and unknown route outcomes. OOF routing must exclude the whole query
fold. `paper/results` is evaluation-only and must never enter a routing context.
Actual read/dispatch audits remain necessary: file preparation does not prove
that a model attended to the content.

`paper/artifact-provenance.json` records source/release hashes. Private storage
paths are replaced by opaque references; measured labels, counts and judgment
text remain unchanged. Original research files are preserved separately. Pure
gate source is exact; scoring functions are extracted verbatim without runtime
orchestration. These adapters do not replace or re-sign an old frozen runtime.

Historical Qwen-named tests use mocked responses, not live services. CI has no
provider credentials. Software tests, static images and successful serialization
are not visual success claims. The source-only C/CG replay must not be merged
with the earlier four-route allocator or later test-informed overlays.
