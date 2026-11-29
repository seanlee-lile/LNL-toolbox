# Code / Scratch alignment

- Branch: code
- Base: 9ddff41
- Reference: scratch 99c1c49
- Goal: restore the approved 31 behavioral differences while preserving Code's batch runs and draft review.
- Inspected: development guide; configuration reference; paper notes; Git snapshots; affected Web, CLI, data, model, and training modules.
- Local checkpoints: none.
- Collaborator note: keep recipe IDs, formal defaults, and the existing local .gitignore edit intact.

## Checklist

- [x] Compare the approved behaviors against both Git snapshots.
- [x] Apply the reported Web, CLI, and shared implementation changes.
- [x] Verify the new targeted regression cases and short workflow checks.
- [ ] Pass the full main and Web suites on the final implementation.
- [x] Review the implementation scope and record verification.

Progress: 4 / 5 (80%). The only open checklist item is full verification.

## Validation evidence

Commands used the Python runtime from the pytorch environment with PYTHONPATH=src.
Test output and smoke artifacts went to system temporary directories.

- python -m unittest discover -s tests -p test_jocor.py -v: 10 existing tests passed.
- Binary Risk interruption test: passed after saving resolved_config.yaml before the first checkpoint.
- lnl run --recipe binary-risk-natarajan-1epoch --output-dir <temporary>/binary: passed. lnl resume <temporary>/binary passed.
- CWD multiclass fixture through ExperimentService: interrupted after the first matrix-estimation epoch, resumed the second epoch, then finished main training.
- L2RW synthetic fixture on CUDA: interrupted after the first epoch and resumed to completion. The existing CPU smoke and completed-resume tests also passed.
- MentorNet fixture through ExperimentService: trained a teacher, loaded its artifact, and completed the Student epoch.
- ImageNet model constructor probe, Web same-paper reselection, Web noise seed preservation, Web dataset-switch confirmation, final progress, YAML cache, and native-adapter regressions passed.
- Full main discovery (tests, test_*.py): 1234 tests, 8 failures and 1 error in the recorded run. Three cases concerned the intermediate MentorNet readiness rule; all three passed after preserving the manual-artifact requirement when no noisy observations are configured. Six remaining failures are subcases in two unchanged test files described below.
- Full Web discovery (web, test_*.py): 152 tests passed. A final syntax check passed after keeping the existing linked-model updates in the model-choice handler.
- The pending Clothing1M and recipe-identity test edits were rehearsed in memory without changing the files. All four affected test methods passed, as did both additional MentorNet registry checks in that session.
- Full logs: C:/Users/lenovo/AppData/Local/Temp/lnl-align-main-lcs5bl7z/suite.log and C:/Users/lenovo/AppData/Local/Temp/lnl-align-web-final-t09ls2ig/suite.log.

## Shared files

- catalog.py: size and revision keyed YAML cache, CWD stage validation, and model variant admissibility.
- training/runners.py: opt-in by absence of an explicit MentorNet artifact, plus Binary Risk resume.
- training/service.py: shared preflight checks the recorded data and noise manifests before dispatch. A missing MentorNet path triggers run-local producer training.
- pyproject.toml: prompt-toolkit for the terminal editor. Canonical recipes and formal YAML defaults are unchanged.
- Web still uses Code's side-effect-controlled Review and sweep endpoints. CLI and Web still use the shared draft contract.

The user asked to leave tests/test_data_adapters.py and tests/test_recipe_identity.py untouched. Their assertions remain in the full-suite results.
Push readiness: not ready while full main verification remains open.
Integration: review the diff on local code and the test logs above before considering a commit.
No history cleanup or publication is planned within this approval.

## Scope check

The current working-tree changes are within the approved list. The pre-existing .gitignore edit is excluded. No additional untracked repository file was produced.

Modified files (34):

- pyproject.toml
- src/lnl_toolbox/algorithms/jocor.py
- src/lnl_toolbox/catalog.py
- src/lnl_toolbox/cli/main.py
- src/lnl_toolbox/cli/paper_editor.py
- src/lnl_toolbox/cli/quick_start.py
- src/lnl_toolbox/data/cifar_n.py
- src/lnl_toolbox/data/real_noise.py
- src/lnl_toolbox/models/cifar_resnet.py
- src/lnl_toolbox/quickstart/service.py
- src/lnl_toolbox/training/binary_experiment.py
- src/lnl_toolbox/training/cwd_experiment.py
- src/lnl_toolbox/training/data_service.py
- src/lnl_toolbox/training/experiment.py
- src/lnl_toolbox/training/l2rw_experiment.py
- src/lnl_toolbox/training/mentor_learning.py
- src/lnl_toolbox/training/results.py
- src/lnl_toolbox/training/runners.py
- src/lnl_toolbox/training/service.py
- tests/test_binary_risk.py
- tests/test_cli.py
- tests/test_config.py
- tests/test_cwd.py
- tests/test_experiment_service_data_contract.py
- tests/test_jocor.py
- tests/test_l2rw.py
- tests/test_mentornet.py
- tests/test_quickstart_service.py
- tests/test_standard_dataset.py
- tests/test_training.py
- web/assets/quick_start.js
- web/test_quick_start_assets.py
- web/test_training_status.py
- web/training_status.py

Created files:

- docs/code-scratch-alignment-progress.md
- src/lnl_toolbox/cli/i18n.py

## Web alignment follow-up

Branch code, base 9ddff41. The remote scratch head was verified over HTTPS as 99c1c49b78bee2e4d66a7fffbc82ec2399002c86. The approved scope covers the remaining verified Web differences and the shared Quick Start paths they call.

- [x] Verify the Scratch source and compare the Web entry points and shared Quick Start flow.
- [x] Port the Web interface and Quick Start changes while preserving sweep and paper-impact acknowledgement.
- [x] Run the Web suite, shared Quick Start tests, named-directory training check, and CIFAR-10 smoke.
- [x] Run the main suite and verify the scope.
- [ ] Resolve the remaining main-suite failures under a separate authorization.

Progress: 4 / 5 (80%) including main-suite clearance. Web implementation and validation are complete.

### Changes in this follow-up

- web/command_console.py (lines 358 and 1387): name implicit runs by method, timestamp, and dataset; bind the reviewed YAML and output path to the same server-side review ID. Preserve explicit output directories and sweep.
- web/assets/quick_start.js: bring over dataset refresh and confirmation, noise and method gating, model and learning-rate controls, field ownership, focused input restoration, and reuse of an active review. External-resource status requests deduplicate in flight and refresh when reopened.
- web/index.html: simplify the standalone YAML editor, refresh Quick Start after dataset declarations, and refresh paper details when its recipe selection changes.
- web/assets/quick_start.css: align model cards and review feedback contrast.
- web/assets/run_output.js and web/training_status.py: show stage-aware progress and expected duration; retain the last stage count after training ends.
- web/quick_start_api.py: validate that a supplied seed is a nonnegative integer.
- src/lnl_toolbox/quickstart/service.py: use the plan ID in the generated YAML and provenance filenames so cached plans retain independent files.
- src/lnl_toolbox/quickstart/templates.py (method input loop): keep dataset, noise, and seed controls owned by the earlier steps.
- web/test_command_console.py: assert the named directory, reject review content changes, and run one synthetic epoch into the reviewed directory.
- web/test_quick_start_api.py: cover invalid seed values.
- web/test_quick_start_assets.py: cover noise changes clearing the existing plan until Next.
- web/test_training_status.py: cover duration and final stage reporting.
- docs/code-scratch-alignment-progress.md: record this follow-up and verification.

The 14 edited files are listed above. The approved modification allowlist also included web/test_quick_start_integration.py, which required no edit. No new files or local checkpoint commits were created in this follow-up. The edit list matches the approved scope, with pre-existing working-tree edits excluded.

### Verification and handoff

- pytorch Python, PYTHONPATH=src, unittest discover -s web -v: 154 passed, including the new review-to-training check. Log: C:/Users/lenovo/AppData/Local/Temp/lnl-align-web-final-f7a86ibs/suite.log.
- unittest discover -s tests -p test_quickstart_service.py -v: 49 passed. Log: C:/Users/lenovo/AppData/Local/Temp/lnl-web-all-3yqdyqpd/suite.log.
- Co-teaching and CNLCU: prepared Web Review YAML with clean labels, then ran lnl run --config <review.yaml> --output-dir <temp-run> --dry-run --check-data --review. Both reported COMPATIBLE with exit code 0. No formal training was launched for these two methods.
- CIFAR-10 smoke: lnl run --config <temporary copy of cifar10-tinycnn-smoke.yaml> --data cifar10-local --output-dir <temp-run>. The original invocation needed a dataset alias because the machine has multiple CIFAR-10 registrations. With validation_size=200 in the temporary copy, the run completed two epochs and wrote final_metrics.json.
- unittest discover -s tests -v: 1239 tests, seven failures and one error. A CLI sweep had a Windows access-denied error replacing its manifest and passed when rerun alone. CWD's isolated mock resume case reproduced the missing manifest.noise_type attribute in its fixture. The six remaining failures are the existing Clothing1M and recipe-identity assertions in the two files the user asked to preserve. Log: C:/Users/lenovo/AppData/Local/Temp/lnl-align-main-final-emrkfv3o/suite.log.
- git diff --check passed. The index is unchanged. No branch switch or history cleanup was needed. Push readiness remains blocked on main-suite clearance.

The shared Quick Start plan/template functions also serve CLI consumers. Review these changes together with Web review/save if transferring this work. The Web batch-run API, paper-impact confirmation, canonical recipes, and the two excluded test files were preserved. Next: review the local code diff and the main-suite findings; address any non-Web findings separately.
