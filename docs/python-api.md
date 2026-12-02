# Python library

From a checkout, use `python -m pip install .` for the base package or
`python -m pip install ".[train]"` for PyTorch. Run your script from your own
project with the interpreter you installed into; no `PYTHONPATH`, CLI or Web
process is needed.

## Supported API

All paths below are under `lnl_toolbox`. The table lists the public imports
and documented contracts supported in this release. Other low-level
components can be used with a pinned version, but their interfaces are not
promised stable. Runner internals, private stages, and raw checkpoint/artifact
schemas are implementation details, not public contracts.

| Module | Supported entry points |
| --- | --- |
| `losses` | NumPy `cross_entropy`, `generalized_cross_entropy`; with Torch, `CrossEntropyLoss`, `GeneralizedCrossEntropyLoss`, `ActivePassiveLoss` and its `NormalizedCrossEntropyLoss`, `MeanAbsoluteErrorLoss`, `ReverseCrossEntropyLoss` components |
| `noise` | `generate_symmetric`, `generate_pairflip`, `generate_class_conditional`, `generate_instance_dependent`, `NoiseManifest`, `PosteriorSnapshot`, `AnchorTransitionEstimator`, `DualTransitionEstimator`, `TransitionArtifact`, `KnownTransition` (conversion to Tensor needs Torch) |
| `selectors`, `algorithms` | `SmallLossSelector`, `SelectionInput`; `ForwardRiskCorrector`, `BackwardRiskCorrector`, `NatarajanUnbiasedRisk` |
| `algorithms.coteaching`, `algorithms.l2rw` | `CoTeachingAlgorithm`, `CoTeachingConfig` with `core.Batch`, `RunState`, `ExperimentContext` and `selectors.LinearKeepRateSchedule`; `meta_reweight` with caller-managed optimization |
| `data`, `training.data_service` | `DatasetAdapter`, `DatasetRegistry`, `DataSpec`, `RawDatasetSplit`, `UnsupportedDatasetSplitError`, `LocalDatasetCatalog`; `DataService` for inspection and injection |
| `catalog`, `core.config_overrides` | `load_papers`, `find_paper`, `select_paper_config`, `default_paper_config`, `discover_recipes`, `recipe_by_id`, `load_recipe_config`, `resolve_config_paths`, `validate_config`; `apply_override` |
| `training`, `evaluation` | `ExperimentService`, `run_experiment`, `run_sweep`; `accuracy`, `selection_precision_recall`, `collect_run_results`, `compare_runs`, `write_report` |

## Components in your own loop

NumPy losses take probabilities. Torch losses below take logits `[B,C]`
and integer observed labels `[B]`, and return differentiable per-sample
losses. Reduce them yourself. Small-loss selection consumes detached scores.
Forward correction uses a row-stochastic matrix with clean classes in rows
and noisy classes in columns; backward correction requires an invertible
matrix. Binary Natarajan risk uses two logits and known class flip rates.

```python
import numpy as np
import torch
from lnl_toolbox.algorithms import ForwardRiskCorrector
from lnl_toolbox.losses import GeneralizedCrossEntropyLoss
from lnl_toolbox.noise import KnownTransition
from lnl_toolbox.selectors import SelectionInput, SmallLossSelector

model = torch.nn.Linear(3, 2)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
observed = torch.tensor([0, 1, 0, 1])
per_sample = GeneralizedCrossEntropyLoss(q=0.7)(model(torch.randn(4, 3)), observed)
ids = torch.tensor([20, 4, 92, 55])
mask = SmallLossSelector(0.5).select(SelectionInput(per_sample.detach(), ids)).selected_mask
before = model.weight.detach().clone()
optimizer.zero_grad(set_to_none=True)
per_sample[mask].mean().backward()
optimizer.step()
assert not torch.equal(model.weight, before)

logits = torch.tensor([[1.0, -1.0], [-0.5, 0.5]], requires_grad=True)
losses = ForwardRiskCorrector().per_sample_risk(
    logits=logits, noisy_targets=observed[:2], base_loss=torch.nn.CrossEntropyLoss(reduction="none"),
    transition=KnownTransition(np.array([[0.8, 0.2], [0.1, 0.9]])),
)
losses.mean().backward()
assert torch.isfinite(logits.grad).all()
```

## Noise and transition estimation

Synthetic corruption takes clean labels as input and outputs observed labels.
The estimator takes **observed** labels with aligned probabilities (not
logits) and unique stable sample IDs. It does not train a model.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from lnl_toolbox.losses import cross_entropy
from lnl_toolbox.noise import (
    AnchorTransitionEstimator, NoiseManifest, PosteriorSnapshot, generate_symmetric,
)

probabilities = np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]])
targets = np.array([0, 0, 1, 1])
assert cross_entropy(probabilities, targets).shape == (4,)
manifest = generate_symmetric(targets, num_classes=2, rate=0.25, seed=7)
with TemporaryDirectory() as tmp:
    path = Path(tmp) / "noise.npz"
    manifest.save(path)
    assert NoiseManifest.load(path).mapping_hash == manifest.mapping_hash

snapshot = PosteriorSnapshot(probabilities, targets, np.array([2, 9, 11, 32]), "demo", "train")
transition = AnchorTransitionEstimator(percentile=97).estimate(snapshot)
assert np.allclose(transition.matrix.sum(axis=1), 1.0)
```

Torch-dependent PDL noise generation is not a base-package guarantee.

## Embed a method

Co-teaching owns backward, the two optimizer updates and `state.step`.
The caller supplies the peers, observed labels and **original dataset IDs**,
sets `state.cycle`, calls the lifecycle hooks, and steps schedulers at the
epoch boundary. Do not use `engine.run_cycles` with this step: both would
increment the counter.

```python
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from torch.utils.data import DataLoader, TensorDataset
from lnl_toolbox.algorithms.coteaching import CoTeachingAlgorithm, CoTeachingConfig
from lnl_toolbox.core import Batch, ExperimentContext, RunState
from lnl_toolbox.losses import CrossEntropyLoss
from lnl_toolbox.selectors import LinearKeepRateSchedule

def make_peers():
    a, b = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    oa, ob = (torch.optim.SGD(m.parameters(), lr=0.1, momentum=0.9) for m in (a, b))
    sa, sb = (torch.optim.lr_scheduler.StepLR(o, 1, gamma=0.5) for o in (oa, ob))
    config = CoTeachingConfig(0.2, 1, LinearKeepRateSchedule(1.0, 0.8, 3))
    return CoTeachingAlgorithm(model_a=a, model_b=b, optimizer_a=oa, optimizer_b=ob,
                               scheduler_a=sa, scheduler_b=sb, loss=CrossEntropyLoss(),
                               device=torch.device("cpu"), method_config=config)

loader = DataLoader(TensorDataset(torch.tensor([[1., 0.], [0., 1.]]),
                                 torch.tensor([0, 1]), torch.tensor([9, 41])), batch_size=2)
x, y, ids = next(iter(loader))
batch = Batch({"input": x, "target": y, "index": ids})
with TemporaryDirectory() as tmp:
    context = ExperimentContext(Path(tmp))
    method, state = make_peers(), RunState()
    method.setup(context)
    method.on_run_start(state)
    method.on_cycle_start(state)
    before_a, before_b = method.model_a.weight.detach().clone(), method.model_b.weight.detach().clone()
    method.step(batch, state)
    assert state.step == 1
    assert not torch.equal(method.model_a.weight, before_a)
    assert not torch.equal(method.model_b.weight, before_b)
    assert method.optimizer_a.param_groups[0]["lr"] == 0.1
    method.on_cycle_end(state)
    method.step_schedulers()
    assert method.optimizer_a.param_groups[0]["lr"] == 0.05

    saved_method, saved_progress = deepcopy(method.state_dict()), deepcopy(state)
    resumed = make_peers()
    resumed.setup(context)
    resumed.load_state_dict(saved_method)
    for algorithm, progress in ((method, state), (resumed, saved_progress)):
        progress.cycle = 1
        algorithm.on_cycle_start(progress)
        algorithm.step(batch, progress)
        algorithm.on_cycle_end(progress)
        algorithm.step_schedulers()
        algorithm.on_run_end(progress)
        algorithm.close()
    assert state.step == saved_progress.step == 2
    for a, b in zip(method.model_a.parameters(), resumed.model_a.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    for a, b in zip(method.model_b.parameters(), resumed.model_b.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
```

`state_dict` stores the algorithm's model, optimizer, scheduler and method
state, not the caller's cycle, data position, or RNG. The example controls
the next batch and uses deterministic CPU layers. If a model, transform or
Loader consumes randomness, the caller also saves/restores the relevant
RNG and sampler state. Full runners manage these separately.

L2RW instead gives you detached weights; you own the actual optimizer step.
The trusted batch must be independently designated for meta-updates, not
the held-out test set.

```python
import torch
from lnl_toolbox.algorithms.l2rw import meta_reweight

model = torch.nn.Linear(2, 2, bias=False)
torch.nn.init.zeros_(model.weight)
x = torch.tensor([[1., 0.], [0., 1.]])
observed = torch.tensor([0, 1])
trusted_x, trusted_y = torch.tensor([[2., 0.]]), torch.tensor([0])
result = meta_reweight(model, x, observed, trusted_x, trusted_y, virtual_learning_rate=0.1)
assert torch.isfinite(result.sample_weights).all()
assert not result.sample_weights.requires_grad
assert result.sample_weights.sum() > 0
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
optimizer.zero_grad(set_to_none=True)
losses = torch.nn.functional.cross_entropy(model(x), observed, reduction="none")
(losses * result.sample_weights).sum().backward()
optimizer.step()
```

## Custom data and complete experiments

An adapter declares a name and aliases, validates a `DataSpec`, and returns
`RawDatasetSplit` from `load(spec, split, seed=...)`. Supply stable IDs within
each original split, observed targets and, only where genuinely available,
clean targets. Declare unsupported roles explicitly; do not label test
samples as trusted training inputs. The following fixture generates small
train/validation/test splits solely to demonstrate the interface.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from lnl_toolbox.data import (
    DatasetRegistry, LocalDatasetCatalog, RawDatasetSplit, UnsupportedDatasetSplitError,
)
from lnl_toolbox.training import ExperimentService
from lnl_toolbox.training.data_service import DataService

class FixtureAdapter:
    name, aliases = "synthetic_library_fixture", ()

    def validate(self, spec):
        pass

    def load(self, spec, split, *, seed):
        offsets = {"train": 0, "validation": 100, "test": 200}
        if split not in offsets:
            raise UnsupportedDatasetSplitError(split)
        ids = offsets[split] + 3 * np.arange(12)
        observed = np.arange(12) % 2
        inputs = np.column_stack((observed, 1 - observed)).astype(np.float32)
        return RawDatasetSplit(inputs, observed, ids, self.name, split, 2,
                               clean_targets=observed, source="library-fixture")

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    data = DataService(DatasetRegistry((FixtureAdapter(),)), LocalDatasetCatalog(root / "datasets.json"))
    service = ExperimentService(data_service=data)
    config = {
        "data": {"name": FixtureAdapter.name, "validation_size": 12},
        "execution": {"runner": "supervised"}, "noise": {"name": "clean"},
        "model": {"name": "feature_mlp", "width": 3}, "loss": {"name": "ce"},
        "loader": {"batch_size": 12, "num_workers": 0},
        "trainer": {"epochs": 1, "device": "cpu"}, "optimizer": {"name": "sgd", "lr": 0.01},
    }
    service.preflight(config)
    assert not (root / "run").exists()
    run = service.run(config, output_dir=root / "run")
    assert (run / "final_metrics.json").exists()
```

Use the same service instance (or an equivalently configured one) for
unfinished `resume`. A sweep takes it as `service=service`. The chosen
registry and catalog are used for both admission and training. Run and
unfinished Resume execute synchronously: start only one full experiment
per process at a time. Nested or overlapping executions are rejected, and
shared data preparation must stay on the active run's thread. Sequential
runs and sweep members can reuse a process. PyTorch DataLoader workers
consume the prepared dataset and are not separate experiments. Web launches
each training job in a separate CLI process; its background thread reads
output. Use separate output directories for independent concurrent runs.
Custom adapters do not let you insert arbitrary models or loaders into a
runner; use direct training steps where supported.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from lnl_toolbox.catalog import load_papers, load_recipe_config, recipe_by_id
from lnl_toolbox.core.config_overrides import apply_override
from lnl_toolbox.evaluation import collect_run_results, compare_runs
from lnl_toolbox.training import ExperimentService, run_sweep

assert load_papers()
recipe = recipe_by_id("importance-reweighting-binary-smoke")
config = apply_override(load_recipe_config(recipe), "optimizer.lr", 0.05)
service = ExperimentService()
with TemporaryDirectory() as tmp:
    root = Path(tmp)
    service.preflight(config)
    run = service.run(config, output_dir=root / "single", recipe=recipe.id)
    assert service.resume(run) == run
    sweep = run_sweep(config, [7, 8], output_dir=root / "sweep", recipe=recipe.id, service=service)
    assert sweep.completed == 2 and sweep.failed == 0
    assert collect_run_results(root / "sweep")
    assert compare_runs(root / "sweep")
```

Use absolute data, artifact and output paths in independent projects (or
resolve supported relative fields against an explicit project root).
`DataService.inspect(..., persist=False)` does not update catalog evidence;
the default inspection can persist it. Training writes to its run directory
and seeds process-wide RNGs. The completed-run no-op is not an unfinished
Resume: unfinished runs recheck data and artifact identity before continuing.
The [CLI guide](toolbox-usage-manual.md) covers the same experiment roles,
readiness checks, and artifacts.
