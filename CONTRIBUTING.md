# Contributing

Open an issue describing the problem or submit a focused pull request with a
reproducible example. Keep scientific changes separate from refactors.

Before submitting:

```bash
python -m pip install -e '.[video,dev]'
python -m unittest discover -s tests -q
python scripts/check_story_contracts.py
python scripts/check_release.py
python scripts/reproduce_paper_tables.py --output-dir outputs/check_tables
python -m build
```

Install FFmpeg >= 6 and ffprobe for media tests. Never add API keys, private
endpoints, model weights, generated videos, cache frames or production ledgers.
Use small deterministic fixtures and mock network/model providers.

Do not rewrite sealed observations, silently remove unknown/failed cases, change
denominators, or call synthetic smoke gains research evidence. New scientific
policies need a new version, a training-only development record, frozen heldout
rules, explicit costs and independent admission/final assessment. Keep original
negative results available. Describe validation and material limitations in PRs.

Contributions are provided under the project's Apache-2.0 license; third-party
code/data must retain their own notices. Do not claim ownership of external work.
