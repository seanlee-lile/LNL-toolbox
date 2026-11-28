"""Public training API; defer training dependencies until a symbol is requested."""

from importlib import import_module

_EXPORTS = {
    "load_checkpoint": ".checkpoint",
    "save_checkpoint": ".checkpoint",
    "run_experiment": ".experiment",
    "ExperimentService": ".service",
    "SweepResult": ".sweep",
    "run_sweep": ".sweep",
    "FeatureSnapshot": ".snapshots",
    "collect_feature_snapshot": ".snapshots",
    "collect_posterior_snapshot": ".snapshots",
    "pretrain_noisy_classifier": ".snapshots",
    "EarlyStopping": ".early_stopping",
    "ArtifactRef": ".artifacts",
    "ArtifactStore": ".artifacts",
    "PipelineArtifacts": ".pipeline",
    "PipelinePhase": ".pipeline",
    "PipelineState": ".pipeline",
    "StandardNoisyERMPipeline": ".pipeline",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | _EXPORTS.keys())
