# Change: Sync Fork with Upstream openpilot 1.0 (December 2026)

## Why
Upstream released openpilot 1.0 on 2026-12-15. The fork was 468 commits behind upstream/master (merge-base `0cf294d8`, the September sync) and still on 0.11.2. This sync absorbs upstream `5df3948e` ("release: openpilot 1.0").

The `v1.0` tag itself points at the stripped release-branch build, which shares no history with master and cannot be merged; `5df3948e` is the master commit that build was cut from (same version, same submodule pins).

## Relationship to PR #64
PR #64 (sync to v0.11.2, October 2026) was never merged. 1.0 contains everything in 0.11.2, so this change
supersedes it and #64 should be closed unmerged. Its one fork-side fix that this merge did not independently
reproduce, the process replay ref pin, is carried over here (re-pinned to the 1.0 commit).

## What Changes

- Merge upstream `5df3948e` (6 content conflicts, 609 files changed upstream):
  - **Autospeed / Experimental mode removed.** End-to-end longitudinal is always a planner candidate; `ExperimentalMode`, `selfdriveState.experimentalMode`, `V_CRUISE_INITIAL_EXPERIMENTAL_MODE`, the exp button, the allow-throttle gate and the in-turn accel budget are gone. New `CurveSpeed` and `AccelBoost`; `initialize_v_cruise(CS, initial_speed)`.
  - **Git LFS replaced by `./lfs.py`** (Hugging Face bucket client, #39206). `.lfsconfig` now sets `fetchexclude = *`, so stock `git lfs pull` fetches nothing.
  - **raylib bindings switched to nanobind** (`import raylib_nb as rl`, #39193).
  - **zmq removed**: swaglog uses a unix datagram socket (#39157); `pyzmq` and `comma-deps-zeromq` dropped.
  - Models: `big_driving_supercombo.onnx` removed in favor of precompiled `big_driving_tinygrad.pkl`; `get_model_metadata.py` and `compile_modeld.py` deleted.
  - Lint tightened again: ruff 0.17.6 with `RUF`, `PLW`, `PGH`, `EXE`, `LOG`, `S113`; ty 1.1 with the blanket `unresolved-import` / `unresolved-attribute` ignores removed; new `check_shell.py`.
  - Manager process API (`sigkill` arg removed, `DaemonProcess(should_run)`), spinner terminate-then-kill, `ExcessiveActuationCheck` and driver-monitoring policy changes (see Impact).
- Conflict resolutions: `docs.yaml` (keep the fork's timeout), `test_calibrationd.py` (upstream's values, fork's formatting), `hud_renderer.py` (drop the exp button, keep the shadow-mode indicator), `check_shebang_format.sh` and `lint.sh` (upstream's quoting/arrays plus the fork's `-a` and Termux exclusions), `uv.lock` (upstream's, relocked for the fork's pytest extras).
- **Fork CI repaired for the LFS change**: `codecov.yml`, `sonarcloud.yml` and `cpp-coverage.yml` called `git lfs pull`, which merged cleanly and would have silently left every model and font as a pointer. They now call `./lfs.py pull`. Same pattern as last sync: upstream changes how something is invoked and the fork's copy keeps the old invocation.
- Adapt 30 fork-owned test files to the 1.0 APIs (tests for removed features deleted, tests for changed behavior rewritten to assert the new behavior, none skipped).
- Reconcile fork code with the tightened lint: mechanical ruff fixes, request timeouts, shell quoting in five fork scripts; ty allowances scoped to the fork's optional heavy dependencies (torch, tensorrt, stonesoup, ...) and to the existing tooling override block.
- Fixes found along the way in fork-owned code:
  - `tools/dgx/model_runner.py`: `gpu.supports_*` were referenced without being called (always truthy), so precision auto-selection always chose FP4. Now called. Untested on real hardware.
  - `tools/shadow/visualize.py`: the CLI called `align_logs` / `load_log`, which never existed; now uses `LogAligner().auto_align` / `load_segment`.
  - `tools/dgx`: ONNX metadata reader re-homed into `model_runner.make_metadata_dict` after upstream deleted `get_model_metadata.py`.

## Impact
- Affected specs: none
- Affected code: fork-owned tests, tooling, CI workflows and lint configuration; no upstream behavior modified beyond the documented conflict resolutions
- **Safety-relevant upstream changes inherited as-is** (the fork's tests now assert them; nothing was loosened beyond what upstream's code requires):
  - `ExcessiveActuationCheck` is more permissive: longitudinal excess counts only after ~1 s of `longActive`; lateral excess requires agreement with steering-derived lateral accel and `vehicleParameters.valid`.
  - `A_CRUISE_MIN` is -0.5 (was -1.2); -1.2 is reserved for `forceDecel`.
  - Driver monitoring gains always-on sleep detection (an addition).
- Risk: Medium-high — larger behavioral surface than the September sync (planner rewrite). 10/10 lint checks pass and 4006 tests pass locally; Linux CI on the sync PR is the authoritative check, especially process replay.
- Known limitation: this environment cannot reach Hugging Face, comma's API or the CI blob store, so the modeld pickles could not be compiled, and 15 network tests plus `test_raylib_ui` (fonts are LFS pointers) could not run here. CI covers them.
