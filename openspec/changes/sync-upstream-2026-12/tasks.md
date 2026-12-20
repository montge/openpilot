# Tasks: Sync Fork with Upstream openpilot 1.0 (December 2026)

## 1. Merge
- [x] 1.1 Fetch upstream; confirm `v1.0` is a release-branch build and pick master `5df3948e` (468 behind, merge-base `0cf294d8`)
- [x] 1.2 Merge; resolve 6 content conflicts; relock `uv.lock`; update all six submodules to the 1.0 pins

## 2. Adaptation
- [x] 2.1 Fork CI: `git lfs pull` -> `./lfs.py pull` in codecov, sonarcloud, cpp-coverage
- [x] 2.2 Adapt 30 fork-owned test files (common, hardware, messaging, manager, car, controls, selfdrived, locationd, modeld, monitoring, tools/lib, dgx)
- [x] 2.3 Lint: ruff, check_shell, ty all green; ty allowances scoped to optional deps and the fork tooling override
- [x] 2.4 Fix dgx precision auto-selection, shadow visualize CLI, dgx metadata reader
- [x] 2.5 Update CLAUDE.md and the dgx/shadow docs for 1.0
- [x] 2.7 Guard upstream's `stale.yaml` to `commaai/openpilot`. It was the one scheduled upstream workflow with no
      repository guard (release and repo-maintenance already no-op on the fork), and with Actions on it labels
      PRs stale after 24/30 idle days and closes them 7 days later -- including the fork's own.
- [x] 2.8 Port the DGX teacher/training code to the 1.0 driving model. CI's first real run failed the fork's
      `TestSupercomboContract`: the model is now stateful with no batch dimension (`new_img`, `desire`,
      `state_img_q` / `state_desire_q` / `state_feat_q` in, `next_state_*` out) instead of
      `img` / `big_img` / `features_buffer` / `desire_pulse`. `teacher.run_frame_pair` runs the modeld loop for a
      two-frame sample (older frame warms the state, newer frame is labeled); `train.student_forward` mirrors it;
      `DummyTeacher` no longer uses the removed `ModelConstants.FEATURE_LEN`. Contract tests rewritten against the
      real model metadata, plus engine-free tests of the two-step run. Checked end to end on CPU against the real
      `driving_supercombo.onnx` with ONNX Runtime (finite outputs, first frame lands in the last queue slot).
      Not run under TensorRT or on a GPU.
- [x] 2.6 Pin process replay refs: `ref_commit` = `5df3948e` (80 ref logs confirmed present on
      `commaai/ci-artifacts@process-replay`). Carried over from PR #64, where the unpinned default compared
      the fork against upstream's latest master and reported false plannerd diffs.

## 3. Validation
- [x] 3.1 `scons` builds everything except the two modeld pickles (LFS-blocked here)
- [x] 3.2 `scripts/lint/lint.sh`: 10/10
- [x] 3.3 `pytest -m "not slow"`: 4006 passed, 180 skipped, 17 failed — 15 network-blocked
      (test_locationd_scenarios 8, test_logreader 4, test_caching, test_agnos_updater, dgx test_dataloader),
      `test_raylib_ui` (LFS-pointer fonts segfault raylib), and one parallel-only flake (4.2)
- [ ] 3.4 CI green on the sync PR, in particular process replay and the three workflows changed in 2.1
      - No workflow ran on PR #66 for its first two pushes: GitHub Actions had been disabled on the repository
        since about 2026-11-06 (last scheduled `stale` run; Dependabot PR #65 of 2026-11-09 got no workflow checks
        either). Re-enabled by the owner on 2026-12-20. Workflows here only trigger on `opened` / `synchronize` /
        `reopened`, so an already-open PR needs a new push to start them.
- [ ] 3.5 Merge to develop (the user's call)

## 4. Follow-ups
- [ ] 4.1 On the DGX box: verify precision selection, and that the TensorRT engine builds and runs the stateful
      1.0 model through `TeacherModel.generate_labels` (uint8 state bindings, two calls per sample); re-measure FPS
- [x] 4.2 `tools/shadow/tests/test_visualize.py` fails one test per parallel run here. Already root-caused in the
      unmerged v0.11.2 sync (PR #64): upstream's `test_logreader.py::test_direct_parsing` leaks a temp file handle
      when its download fails, and `-Werror` promotes the `ResourceWarning` in whichever test triggers GC.
      Network-blocked sandboxes only; cannot occur on CI.
- [ ] 4.3 `openpilot/tools/shadow/setup/ubuntu-setup.sh` still installs stock git-lfs; harmless, but the device setup should move to `./lfs.py`
- [ ] 4.4 `controls/tests/test_longitudinal_planner.py` FCW tests are tautological (pre-existing); with 6.6 from the September sync, consolidate the two planner suites
- [ ] 4.5 September follow-ups 6.1-6.5 remain open (np.random migration, ty override cleanup, dependency budget, MISRA baseline, SonarCloud token)
