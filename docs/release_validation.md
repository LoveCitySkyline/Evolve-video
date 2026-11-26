# Release validation (2026-11-26)

Local validation used Python 3.12.14 on macOS ARM64, FFmpeg 6.0 and ffprobe 6.0.
External binaries were temporary test dependencies, not added to the repository.

| Check | Observed result |
|---|---|
| Full offline unit/media regression | 1,322 tests passed |
| Portable paper-specific tests | 19 tests passed (included above) |
| Original story-contract checker | 18 pilot tasks / 108 declared shots valid |
| Archived validation/test table replay | 40 rows exactly match sealed aggregates |
| Release preflight | PASS; 160 TRAIN histories; no flagged credentials/private runtime locations |
| Memory domain | No non-TRAIN VBench case references in the released training memory |
| Source and wheel build | Successful |
| Package metadata | `twine check` passes for both artifacts |
| Installed wheel smoke | Offline CLI imports and runs outside the source tree |
| Existing local work | Original source worktree hash inventory unchanged during preparation |

Provider calls in regression tests are mocks. No new experimental generation,
visual relabeling, Qwen service, old worker or recurring monitor was started.
The Python 3.10/3.12 Linux matrix is configured in GitHub Actions; consult the
actual workflow status rather than interpreting this local record as a CI pass.
