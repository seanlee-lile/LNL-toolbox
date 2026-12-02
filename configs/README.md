# Configuration and data reference

Use a complete YAML with `schema_version: 1` and `kind: experiment` to run by
path. A `kind: fragment` YAML is only a reference; fragments do not compose
automatically. Dedicated producer files, such as MentorNet Teacher configuration,
are not ordinary experiment recipes. Start with a nearby maintained recipe
and run `lnl validate` after editing. See the [user guide](../docs/toolbox-usage-manual.md)
for the command workflow.

## Recipe names and files

| Term | Meaning |
| --- | --- |
| Built-in recipe | A complete config registered under a stable canonical ID. The manifest explicitly declares `id`, `path` and `profile`. |
| Profile | `smoke` for workflow checks, `reproduction` for paper-related settings, `experiment` otherwise. Not derived from the file name. |
| Paper and variant | The Paper catalog links one paper to recipe IDs and may distinguish different dataset/noise/protocol variants. A method's implementation switch is a separate YAML field. |
| Runner | Execution lifecycle, commonly declared by `execution.runner`. Several methods can share a runner. |
| Fidelity, result, availability | Fidelity says what the protocol intends to match; measured results need evidence; availability depends on data, resources and environment. |

Files under `configs/methods/` are grouped by method. Only registered entries
appear as built-in recipes. Packaged-only producers/support configs and
unregistered support or legacy files keep their existing roles. Use canonical
IDs in scripts; for a published Paper recipe's current path use
`lnl papers config <paper> --profile <profile> --variant <variant> --path-only`.
A rename does not change its ID. Existing saved runs should not be renamed or
edited as part of a config relocation.

Authoring a built-in recipe also requires explicit catalog and package
registration; see the [developer guide](../docs/development-guide.md#extend-a-method-or-dataset).
The previous filename mapping remains in the [migration record at the naming commit](https://github.com/seanlee-lile/LNL-toolbox/blob/b07e0f6af6dde4f2054d1a290794197ccb29d75d/configs/README.md).
It is not a source of current defaults. Historical standalone
VolMin is not a required predecessor of VolMinNet.

## Data, noise, and split identity

- `data.name` selects an adapter, not a machine path. Prefer a registered alias
  with `--data` or provide the adapter's explicit source fields in custom YAML.
  Use `--root` for directory registration and `--path` for single-file sources.
  Multiple registered sources for the same adapter require unambiguous selection.
- A sample is identified by dataset, source split and stable global index.
  Batch order, transforms, subsets and shuffling do not change that identity.
  Method-specific splits and manifests must preserve source IDs. Test is never
  a substitute for missing validation or trusted training inputs.
- A Noise Manifest is a mapping from sample IDs to observed training targets for
  a particular data identity and split. Persist the realized mapping and source
  identity with the run. Do not infer it again from a rate or row position.
- On the generic synthetic-noise path, choose generated noise (`noise.name`,
  `rate`, `seed` where applicable) **or** a supplied `noise.manifest`, not both.
  Native noisy data and external label artifacts follow their adapter and
  runner contracts; a dataset's measured noise rate is not a method prior.
- Validation may use clean or noisy targets as declared by the method. Keep
  train, validation, trusted/meta data and held-out test roles explicit.
  Clean labels reserved for evaluation must not enter noisy training updates.
  An explicitly documented author-evaluation exception is not a toolbox default.
- Clothing1M preserves native splits by default. Custom YAML may explicitly
  use `data.noisy_validation_manifest` (keys from the original noisy train
  list) or `data.clean_train_manifest` (separate clean-train role). These paths
  are relative to `data.root`. An explicit adapter request for the clean-train
  split can also use the installed native key list; neither source is
  automatically pooled into ordinary training.

## Methods and external resources

A conditional recipe is structurally registered, not guaranteed ready.
Availability checks can require matching dataset, source model, expected role,
schema, artifact identity or preprocessing. A path that exists is not
sufficient. See [method-specific notes](../papers/README.md#method-notes).
Examples include DLD feature weights, PCSE source runs, the CAL aligned label
artifact and the MentorNet Student producer handoff. No arbitrary checkpoint,
random substitute or label file should be passed off as the formal resource.

Where supported, `optimizer`, `scheduler`, `loader`, and `trainer` describe
generic controls. Dedicated methods may have phase-local fields, with different
budgets or model-selection rules. Do not reproduce a formal budget by only
raising epochs in a smoke file. Use the actual recipe and inspect its overrides.

The maintained reference fragments `algorithm/cnlcu-hard.yaml` and
`algorithm/nce.yaml` give context-specific defaults, not a complete algorithm
library. There is no automatic fragment merge. For the older interactive CLI,
external projects can still supply local `configs/experiment/` templates;
that is a compatibility lookup, not the layout of packaged built-ins.

## Run artifacts and Resume

Keep the run directory as a set. `resolved_config.yaml` records what was
executed; environment and data manifests record source facts. The runner's
metrics, recorded selection/checkpoint role, and `final_metrics.json` (where
produced) define the reporting result. A result need not come from `best.pt`;
use the documented method selection policy. A checkpoint alone does not prove
completion.

A checkpoint contains the runner's recoverable state: model/optimizer,
scheduler, RNG/loader RNG, counters and method-specific components as required.
Artifact references identify a role, provenance and compatibility contract.
Do not swap weights or manifests by file name or fabricate missing state.

For directory Resume, keep `resolved_config.yaml` and the associated
checkpoint and external identities. Completed runs are a no-op; unfinished
runs must pass current admission and retain the original split/noise
realization. Runtime validation and schema compatibility determine whether a
checkpoint role or changed budget is supported. See
[Inspect and resume a run](../docs/toolbox-usage-manual.md#4-inspect-and-resume-a-run).
