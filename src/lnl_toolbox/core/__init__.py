"""Framework contracts that do not depend on a task, model library, or LNL method."""

from importlib import import_module

_EXPORTS = {
    "Algorithm": ".algorithm",
    "Batch": ".batch",
    "Component": ".component",
    "Stateful": ".component",
    "ExperimentContext": ".context",
    "Evaluator": ".evaluator",
    "Artifact": ".result",
    "CandidateLabelResult": ".result",
    "PseudoLabelResult": ".result",
    "SoftTargetResult": ".result",
    "StepResult": ".result",
    "RunState": ".state",
    "ObjectiveConsumer": ".objectives",
    "ObjectiveResult": ".objectives",
    "ArtifactRef": ".storage",
    "ArtifactSink": ".storage",
    "Checkpoint": ".storage",
    "CheckpointStore": ".storage",
    "CandidateSetProvider": ".targets",
    "ComplementaryLabelResult": ".targets",
    "LabelProvider": ".targets",
    "PseudoLabelProvider": ".targets",
    "SoftTargetProvider": ".targets",
    "TargetInput": ".targets",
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
