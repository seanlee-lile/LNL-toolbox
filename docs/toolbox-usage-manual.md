# LNL Toolbox user guide

The CLI is the full, scriptable interface. The optional [Web console](../web/README.md)
provides a graphical view of the same experiment workflow. For installation and
a CPU experiment with no external data, follow the [README first run](../README.md#install-and-run-your-first-experiment).
Use `lnl doctor` when setting up a new machine; use `lnl <command> --help` for the
complete options of a command.

## 1. Prepare and inspect data

Synthetic recipes generate their own data. For real data, obtain it from the
provider; registration does not download data. Use an adapter that understands
the layout and label semantics of your source. For CIFAR, use the official Python
archives: a CIFAR-10 root contains `data_batch_1` through `data_batch_5`,
`test_batch`, and `batches.meta`; a CIFAR-100 root contains `train`, `test`, and
`meta`. Pass the directory containing those files, not the unopened archive.

```sh
lnl data list
lnl data register local-cifar10 --adapter cifar10 --root /path/to/cifar-10-batches-py
lnl data inspect local-cifar10
```

Replace the example path with your local path (quote it if it contains spaces).
Single-file adapters use `--path` instead of `--root`. Registration stores a
machine-local locator under an alias, not an experiment manifest. The catalog is
separate from recipe YAML; set `LNL_DATA_CATALOG` to use an explicit catalog file.

- `data status` and `data path` report known state and location.
- `data inspect` actually checks the adapter and records what it can establish.
- `data verify <alias> --recipe <id>` performs a short real training verification;
  it is not required just to register a source and is not a paper result.

Only declare facts the adapter cannot determine. Native-label origin and dataset
noise rate are not the method's noise prior. See the
[configuration reference](../configs/README.md#data-noise-and-split-identity) for
sample identities, native splits, manifests, and external labels.

## 2. Choose a method or build a config

```sh
lnl list experiments --profile smoke
lnl papers list
lnl papers show gce
lnl papers config gce --profile smoke --path-only
```

A **paper** describes a method and may associate multiple **recipes**. A
**recipe** is a named experiment configuration, not evidence of a successful
run. A smoke recipe checks the workflow. For a scientific comparison, inspect
the exact variant, dataset, noise, budget, selection split and fidelity in the
[paper and evidence index](../papers/README.md). A paper's default need not be
available on your machine.

Choose one source:

| Need | Entry point |
| --- | --- |
| Stable built-in experiment | `lnl run --recipe <id>` |
| Your own YAML or an explicitly edited copy | `lnl run --config <file>` |
| New config based on a recipe | `lnl compose create` or `lnl papers edit`; review the resulting YAML |
| Short, explicit override | `lnl run --recipe <id> --set optimizer.lr=0.01` |
| Data-first guidance | `lnl start --dry-run` to rehearse without training |
| Existing terminal wizard | `lnl-train` or `lnl-clean-train` interactive entry when launched without arguments |

`--set` applies to the execution config and does not edit the source file.
Composition is for compatible components, not arbitrary replacements in
method-owned training phases. Editors do not replace validation or production
admission. Keep the resulting YAML or exact override arguments for provenance.

Guided edits such as changing LR preserve the selected plan's validation
policy. To request a new holdout explicitly, use `split training_pool` in
the terminal or the corresponding Web checkbox. Use `split preserve` or
`undo` in the terminal to keep the plan's policy. Switching datasets can
select a different compatible plan; check its effective split in Review.
Review reports changes to split settings and lists deviations from the
paper reference that require confirmation. A matching validation count
alone does not establish identical sample membership.

## 3. Validate, preview, and run

For example, after inspecting the registered CIFAR-10 alias above:

```sh
lnl validate --recipe cifar10-symmetric-ce-smoke --data local-cifar10 --check-data
lnl run --recipe cifar10-symmetric-ce-smoke --data local-cifar10 --dry-run
lnl run --recipe cifar10-symmetric-ce-smoke --data local-cifar10 --output-dir runs/cifar10-smoke
```

`validate` checks the configuration without training; `--check-data` also
checks the real data and execution prerequisites. `run --dry-run` previews
the effective run and normally checks data; use `--no-check-data` only for a
static preview. Formal `run` rechecks current readiness before invoking the
runner. If prerequisites are missing, resolve the reported source or identity
problem rather than bypassing the check.

For a clean baseline use the same workflow and a clean recipe, such as
`cifar10-clean-smoke`. The legacy `lnl-clean-train` launcher is clean-only.
`lnl-train`, `lnl-inspect-data`, and `lnl-make-noise` also remain available;
prefer the unified CLI for new workflows.

## 4. Inspect and resume a run

Use the run directory, not a recipe name:

```sh
lnl report runs/cifar10-smoke
lnl resume runs/cifar10-smoke --checkpoint last
```

A completed run is left unchanged by `lnl resume`. An unfinished run uses its
saved resolved configuration and a supported checkpoint; it must still pass
current admission. Keep the run directory, identity-bearing manifests, and any
required external sources. `lnl run --resume CHECKPOINT` is a different
operation: an explicit config plus a checkpoint, subject to that runner's
compatibility rules. Do not use it as a synonym for resuming a directory.

Read `final_metrics.json` and `metrics.jsonl` where produced. Check the split,
selection checkpoint and protocol before comparing accuracy: clean test,
noisy validation and training accuracy answer different questions. Preserve the
resolved configuration and metadata even when a run fails. See the
[configuration reference](../configs/README.md#run-artifacts-and-resume) for the
artifact boundary.

## 5. Repeat and compare

```sh
lnl sweep --recipe importance-reweighting-binary-smoke --seeds 1 2 3 --output-dir runs/seed-sweep --dry-run
lnl sweep --recipe importance-reweighting-binary-smoke --seeds 1 2 3 --output-dir runs/seed-sweep
lnl compare runs/seed-sweep
```

Start with a dry-run to see the planned members. Use the same sweep directory
when continuing the same plan. Members are admitted independently at execution;
one failure does not prevent later valid members from running, but the sweep
still reports failure. For controlled comparisons, keep data identity, split,
noise, metric and selection policy fixed; name the intended differences. A
single good seed cannot stand in for a multi-seed paper result.

Further reading: [configuration and data contracts](../configs/README.md),
[paper-specific protocols](../papers/README.md), and
[Web startup and review](../web/README.md).
