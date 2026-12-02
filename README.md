# LNL Toolbox

LNL Toolbox is a research toolkit for learning with noisy labels. It lets you
compare methods under explicit dataset splits, noise realizations, and evaluation
protocols. Recipes have stable identifiers, check prerequisites before execution,
and record the resolved configuration and results. You can reuse components for
new objectives or add a dedicated runner when a method needs its own lifecycle.

For example, the toolbox includes GCE and APL robust losses, Co-teaching and
DivideMix training workflows, and transition estimation with VolMinNet. Use the
[paper and evidence index](papers/README.md) to find supported methods, variants,
prerequisites, and known differences from the original publications.

## Use as a Python Library

Import losses, noise generators, and estimators into your own research code,
or use the supported Co-teaching and L2RW interfaces in your training loop.
For a complete experiment managed by Toolbox, call `ExperimentService`
directly from Python. No CLI or Web process is needed.

From a checkout, use `python -m pip install .` for NumPy components or
`python -m pip install ".[train]"` for PyTorch. The
[Python guide](docs/python-api.md) lists supported imports and runnable examples.

## Use as an Experiment Toolbox

The `lnl` CLI supports built-in recipes, custom YAML, multi-stage training,
Resume, and parameter sweeps. The optional local Web console adds guided
setup, interactive review, and visualization.

### Install and run your first experiment

Use Python 3.10 or newer. In an active virtual environment, run these commands
from the root of the source checkout:

```sh
python -m pip install -e ".[train]"
lnl validate --recipe importance-reweighting-binary-smoke --check-data
lnl run --recipe importance-reweighting-binary-smoke --output-dir runs/first-smoke
python -m json.tool runs/first-smoke/final_metrics.json
```

This CPU smoke recipe generates a synthetic binary dataset. It needs no dataset
download or pretrained checkpoint. Use a new output directory for a fresh run.
A successful smoke run verifies the workflow, not a paper result.

### Find methods and use your data

```sh
lnl papers list
lnl list experiments --profile smoke
lnl data list
```

See the [user guide](docs/toolbox-usage-manual.md) to register a local dataset,
choose a recipe, and review an experiment before training. Use
`lnl <command> --help` for command options.

For graphical use, run `lnl web` from the source checkout. See the [Web
guide](web/README.md) for local startup and review. A standalone wheel does not
provide the complete main Web console.

## Interpreting reproducibility claims

A method implementation, a paper-aligned configuration, current run readiness,
and numerical reproduction are different claims. A `reproduction` recipe
profile does not establish a reproduced result.

## Configuration, contributing, and citation

- [Configuration reference](configs/README.md): config structure, recipe identity, and data contracts.
- [Developer guide](docs/development-guide.md): extending the toolbox and running tests.

When citing work that uses LNL Toolbox, include the repository URL, the release
tag or Git commit used, the recipe ID or resolved configuration, and citations
to the original methods. See [LICENSE](LICENSE) for the software license.
