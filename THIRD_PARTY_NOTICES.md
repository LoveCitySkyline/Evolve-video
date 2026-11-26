# Third-party notices

- Original project-owned source is Apache-2.0; it does not grant a license to
  proprietary video backbones, service accounts, external weights or videos.
- VBench-Story550 files under `benchmarks/story550` come from
  `shantelal8/VBench-Story550`, revision
  `4cadc3af366554e3547e5b819e1f4e21c8405d2b`. Its original Apache-2.0 text is
  retained in that directory. The public upstream dataset specification is
  unchanged; our execution and evaluation layers are separate.
- External benchmark adapters and legacy catalogs describe third-party tools;
  they do not bundle or relicense those tools. Observe each upstream license.
- FFmpeg/ffprobe are external executables, not redistributed in this repository.
  Applicable FFmpeg license terms depend on the installed build.
- NumPy, OpenCV, certifi and other Python dependencies remain under their
  respective upstream licenses. They are resolved during installation.
- Human-audit videos and any private source assets are outside this code license.

Local experiment paths have been removed from release JSON artifacts. Their
source hashes remain for attribution and audit; redaction does not certify that
every original private artifact is publicly available.
