"""Public data API; defer training dependencies until a symbol is requested."""

from importlib import import_module

_EXPORTS = {
    "BinaryBenchmark": ".binary_benchmarks",
    "load_binary_npz": ".binary_benchmarks",
    "CifarData": ".cifar",
    "default_data_root": ".cifar",
    "load_cifar10": ".cifar",
    "load_cifar100": ".cifar",
    "summarize_cifar": ".cifar",
    "DataProtocol": ".contracts",
    "DataRequirements": ".contracts",
    "DataRole": ".contracts",
    "DataSpec": ".contracts",
    "DatasetAdapter": ".contracts",
    "DatasetIdentity": ".contracts",
    "InputSpec": ".contracts",
    "NoiseDescriptor": ".contracts",
    "RawDatasetSplit": ".contracts",
    "Sample": ".contracts",
    "SampleKey": ".contracts",
    "UnsupportedDatasetSplitError": ".contracts",
    "LocalDatasetCatalog": ".local_catalog",
    "LocalDatasetRecord": ".local_catalog",
    "MentorFeatureDataset": ".curriculum",
    "MentorFeatureRecord": ".curriculum",
    "NeighborGraphArtifact": ".neighbors",
    "NoisyTargetDataset": ".noisy_dataset",
    "BinaryPreprocessingConfig": ".preprocessing",
    "BinaryPreprocessor": ".preprocessing",
    "DatasetRegistry": ".registry",
    "SemiSupervisedBatch": ".semi_supervised",
    "TorchCifarDataset": ".torch_cifar",
    "build_cifar_transform": ".torch_cifar",
    "stratified_split": ".torch_cifar",
    "IndexedDatasetView": ".views",
    "InputViewDataset": ".views",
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
