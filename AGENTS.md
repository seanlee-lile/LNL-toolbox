# Repository guidelines

Read the [developer guide](docs/development-guide.md),
[configuration contract](configs/README.md) and affected
[method notes](papers/README.md) before changing experiment behavior. Source and
tests are the authority for what is currently implemented; historical records
are evidence, not current specs.

## Engineering constraints

- Python 3.10 or newer. Follow existing formatting and type conventions. Put
  task-neutral contracts in `core/`; keep policy in the responsible service or
  runner. Prefer small components over changes that cross several layers.
- Built-in configuration lives under `configs/methods/` and is indexed by the
  recipe manifest. Keep canonical IDs, profiles, Paper associations and split
  semantics stable unless explicitly approved. Reference fragments are not
  runnable recipes.
- Preserve stable global sample identities, noise realization, resolved
  configuration and checkpoint state. Keep clean labels, test, and selection
  roles separated except for explicit, documented protocols.
- Do not track local data, user YAML, training artifacts, debug files or
  environment-specific paths. Preserve existing collaborator and untracked
  content. Don't modify a formal default or weaken admission, provenance or
  Resume checks to make a fixture pass.

## Approval and verification

- Inspection, editing, local commits and remote publication are separate
  permissions. Before a non-trivial edit, propose exact files to modify,
  create or remove, shared-file conflicts, and verification; wait for scope
  approval. Stop before expanding an approved scope.
- Do not switch branches, commit, stage, merge/rebase, rewrite history, clean,
  delete branches or push without the applicable authorization. Use explicit
  paths for staging after authorization; never stage unrelated changes.
- Run focused tests first. Run the applicable Main, Web or Scratch suites in
  separate processes for shared production changes and release checks. For
  training changes, verify relevant smoke, Resume and fallback paths. Preserve
  real Node/CUDA assertions; report unavailable execution as skipped or
  unverified instead of lowering checks.
- Before handoff, report actual scope, validation evidence and known gaps.
  Track long-lived decisions separately from daily implementation and test
  output. Do not publish or claim verified behavior from unrun checks.
