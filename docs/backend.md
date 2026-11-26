# Backend setup

The H3 client connects to an already running compatible service; model weights
and their license are not included. Provision your own service separately.
Installation, offline inspection and table replay do not launch video jobs.

1. Install FFmpeg >= 6 and ffprobe and `pip install -e '.[video]'`.
2. Configure your endpoints, e.g. `H3_FL2VA_URL=http://127.0.0.1:30010` and
   `H3_REF2VA_URL=http://127.0.0.1:30011`.
3. Record the actual model/revision, parameters, seed and supported durations.
   Verify service/media compatibility before reuse. Model path strings alone do
   not establish identical weights.
4. The wire-format adapter is `src/evovideo_skill/h3_api.py`; media contracts live
   in `h3_media.py`. See their mocked tests. Authorize and freeze a small pilot
   before committing a full acquisition budget.
5. Persist request identity and permanent cost before submission. On timeout or
   uncertain submission, inspect the native ID/cache/receipt; never blindly
   repeat a paid POST. Rejected, failed and uncertain costs remain charged.
6. Isolate routing/admission/final contexts and record the exact reviewer model.
   `.env.example` is a template, not an instruction to revive an old verifier.

Verify actual frame counts, retained endpoints and concat timestamps; requested
duration is not proof of returned duration. Map evidence to actual movie times.
The extended [historical H3 guide](../README_MINIMAX_H3.md) covers earlier
interfaces whose verifier defaults are not the paper evaluation configuration.
