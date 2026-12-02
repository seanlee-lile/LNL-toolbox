# Developing LNL Toolbox

Use Python 3.10+ and a clean environment. Install from the checkout with
`python -m pip install -e ".[train,dev]"`. For CUDA, install PyTorch using the
distribution appropriate for the machine; a GPU is not needed for the
[README smoke](../README.md#install-and-run-your-first-experiment).
`pyproject.toml` declares install dependencies. `requirements.txt` records a
pinned environment for comparison, not another install interface.

## Execution and dependencies

```text
Python ExperimentService / CLI Expert / CLI Guided / optional Web
    → catalog, shared parameters and application services
    → RunnerSpec and a method-owned training lifecycle
    → reusable contracts, adapters, models, objectives and evaluators
```

- **CLI Expert** is the noninteractive execution and automation interface.
  It accepts recipes, custom YAML and explicit `--set`. It does not consult
  interactive field permissions.
- **CLI Guided** and **Web** build and review drafts. They share
  `lnl_toolbox.parameters`, QuickStartService and config validation.
  Presentation can differ; do not duplicate permissions, types, field paths or
  scientific adaptation rules. The shared metadata is stored once under
  `web/` for source use and installed as package data for CLI editors; it
  does not make CLI depend on the Web server.
- **Services** own data inspection, compatibility and final execution admission.
  Review, cached compatibility and a prior successful run never authorize a
  fresh Run, unfinished Resume or sweep member.
- **Runners** own actual phases, resource consumption, training state,
  selection and result-producing roles. Runner dispatch is explicit.
  `core/` defines reusable interfaces; concrete models and algorithm code
  must not depend on UI, CLI parsing or catalog presentation. Do not force
  every algorithm into the same train loop. Producer workflows may have a
  separate lifecycle and output artifact.
- **Scratch** is experimental; it still has its own runtime, package resources
  and tests. It is not a supported replacement for the formal runner path.

## Contracts to preserve

The [Python guide](python-api.md#supported-api) lists the public library
surface. Preserve those import paths and their documented behavior. A module
being importable does not make its runner, private stage functions, or raw
checkpoint/artifact schemas stable. Public Python runs use the same
`ExperimentService` admission as the CLI; do not duplicate that path.
Standalone Python components do not require that service or a UI.

The [configuration reference](../configs/README.md) covers user-visible
identity, split, manifest, artifact and Resume behavior. In the implementation:

- Raw adapters declare sample keys, input/label capabilities, and data roles.
  A global index is stable **within the original dataset and split**; it is
  not a loader position. Persist index arrays with per-sample state, and
  explicitly support sparse IDs. Noisy wrappers preserve inputs and IDs and
  replace only the agreed target. A dataset fingerprint and ID alignment
  are separate from mere length agreement.
- `core.Batch` is a neutral envelope. The ordinary supervised payload contains
  `input`, observed `target` and source `index`; shapes depend on the input
  modality. Do not infer batch semantics from train/test filenames. Evaluation
  labels and oracle flip masks do not enter ordinary training.
- `RunnerSpec` declares method requirements. Consume data by declared role;
  trusted/meta data are not scraped from validation or test. A method-owned
  noisy validation protocol and a test report have separate roles.
- Noise manifests persist explicit ID→target mapping, source identity and
  realization. A restored runner uses the saved map and must reject wrong
  identity instead of regenerating or reindexing it.
- Restore required model/optimizer/scheduler, RNG, selection/counters and
  method state under the compatible runner contract. Preserve checkpoint
  role, Resume no-op for completed results and artifact provenance checks.
  Never make a missing state recoverable by inventing defaults.
- Emit progress and inspection records as observations only. Do not change
  stored metric meaning, selection or train ordering. Keep machine-readable
  output (including Sweep JSON stdout) parseable.

## Extend a method or dataset

1. Choose a component when the existing lifecycle is sufficient (for example,
   a per-sample loss). Register it in the existing plugin/component path and
   use the same model/data/runner validation. Add a dedicated runner only
   when phase or state ownership requires it.
2. For a dataset adapter, implement source/layout validation, role loading,
   observed vs clean label semantics, stable IDs, capability declarations and
   fingerprints. Register it in the data registry; use the shared data service
   for inspection and compatibility. Cover unsupported roles and identity
   mismatches in tests.
3. Add complete experiment YAML and an explicit `id/path/profile` entry in
   `src/lnl_toolbox/cli/data/recipe_catalog.json`. Sync the package data files
   and any existing public/conditional resource projections. Only use
   `src/lnl_toolbox/paper_catalog.json` when adding a supported association;
   preserve association order and defaults. Keep profile, canonical ID and
   implementation variant separate. Packaged-only resources are not recipes.
4. Add targeted tests for math/contracts, admission before runner invocation,
   artifact identity and interrupted Resume when applicable. Add a short
   [method note](../papers/README.md) only for provenance, real limitations or
   protocol differences not captured by metadata. A smoke result is not
   paper evidence.

## Verify changes

Run focused checks first. For shared contracts or release verification, run
the suites in separate processes:

```sh
python -m unittest discover -s tests -v
python -m unittest discover -s web -p "test_*.py" -v
python -m unittest discover -s src/lnl_toolbox/scratch/tests -v
```

CI uses Node for JavaScript-dependent cases; local skips are not browser
validation. Report CUDA and browser limitations explicitly. If packaging is
affected, build wheel and sdist outside the working tree and validate
discovery plus resource access from an isolated install. Avoid committing
unrelated data, run output, config changes or local environment files.
