# Data and artifact availability

## Story350

`benchmarks/story350` contains 350 task specifications and the 200/50/100 split.
It is separate from Story550. Draft reference-asset specifications are not actual
generated images. Do not silently combine task versions or remove blocked tasks.

## VBench-derived Story550

`benchmarks/story550` redistributes train/validation/test JSONL and the scorer from
[shantelal8/VBench-Story550](https://huggingface.co/datasets/shantelal8/VBench-Story550),
revision `4cadc3af366554e3547e5b819e1f4e21c8405d2b`, with its
[Apache-2.0 license](../benchmarks/story550/LICENSE) unchanged.
Task wording, splits and the upstream scoring function are unchanged.

Official splits are 350/50/150, comprising 160/25/65 expanded multi-shot stories
and 190/25/85 single-shot tasks. Single-shot cases use fixed IG; cross-shot
strategies are not applicable. Four interrupted test stories remain unresolved.

## Included and excluded

The public TRAIN memory contains 160 histories. Validation/test endpoint
snapshots are evaluation-only audit inputs, not routing features. Provenance and
checksum records accompany the sanitized artifacts.

Generated videos, frame caches, proprietary weights, credentials, production
ledgers, SSH targets, private assets and manuscript drafts are not bundled. Full
new video experiments need separate service/media access. A historical human
audit collection has its own access/consent scope and is not relicensed here.
