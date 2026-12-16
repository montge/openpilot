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

## 3. Validation
- [x] 3.1 `scons` builds everything except the two modeld pickles (LFS-blocked here)
- [x] 3.2 `scripts/lint/lint.sh`: 10/10
- [x] 3.3 `pytest -m "not slow"`: 4006 passed, 180 skipped, 17 failed — 15 network-blocked
      (test_locationd_scenarios 8, test_logreader 4, test_caching, test_agnos_updater, dgx test_dataloader),
      `test_raylib_ui` (LFS-pointer fonts segfault raylib), and one parallel-only flake (4.2)
- [ ] 3.4 CI green on the sync PR, in particular process replay and the three workflows changed in 2.1
- [ ] 3.5 Merge to develop (the user's call)

## 4. Follow-ups
- [ ] 4.1 Verify dgx precision selection and `make_metadata_dict` on the DGX box against real 1.0 models
- [ ] 4.2 `tools/shadow/tests/test_visualize.py::test_plot_correlation_scatter` fails only under xdist: a `ResourceWarning`
      for an unclosed temp file leaks from another test on the same worker and `-Werror` promotes it. Passes alone. Find the leaker.
- [ ] 4.3 `openpilot/tools/shadow/setup/ubuntu-setup.sh` still installs stock git-lfs; harmless, but the device setup should move to `./lfs.py`
- [ ] 4.4 `controls/tests/test_longitudinal_planner.py` FCW tests are tautological (pre-existing); with 6.6 from the September sync, consolidate the two planner suites
- [ ] 4.5 September follow-ups 6.1-6.5 remain open (np.random migration, ty override cleanup, dependency budget, MISRA baseline, SonarCloud token)
