from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

from lnl_toolbox.catalog import load_recipe_config, recipe_by_id
from lnl_toolbox.core.config_schema import runtime_experiment_config
from lnl_toolbox.data.contracts import (
    DataSpec,
    RawDatasetSplit,
    UnsupportedDatasetSplitError,
)
from lnl_toolbox.data.local_catalog import LocalDatasetCatalog
from lnl_toolbox.data.registry import DatasetRegistry
from lnl_toolbox.training.data_service import DataService
from lnl_toolbox.training.runners import RunnerSpec
from lnl_toolbox.training.service import ExperimentService


class _Adapter:
    name = "cifar10"
    aliases = ()

    def validate(self, spec: DataSpec) -> None:
        if spec.root is None or not spec.root.is_dir():
            raise FileNotFoundError(spec.root)

    def load(self, spec: DataSpec, split: str, *, seed: int) -> RawDatasetSplit:
        del spec, seed
        if split == "validation":
            raise UnsupportedDatasetSplitError("split must be train or test")
        count = 20 if split == "train" else 10
        labels = np.arange(count, dtype=np.int64) % 10
        return RawDatasetSplit(
            np.zeros((count, 32, 32, 3), dtype=np.uint8), labels,
            np.arange(count, dtype=np.int64), self.name, split, 10,
            clean_targets=labels, source="fixture",
        )


class ExperimentServiceDataContractTests(unittest.TestCase):
    @staticmethod
    def _python_experiment(directory, name, source="injected", *, isolated=True):
        from lnl_toolbox.data.sources import SyntheticAdapter

        class Adapter(SyntheticAdapter):
            def load(self, spec, split, *, seed):
                return replace(super().load(spec, split, seed=seed), source=source)

        data_service = DataService(
            DatasetRegistry((Adapter(name),)) if isolated else None,
            LocalDatasetCatalog(Path(directory) / "datasets.json"),
        )
        config = {
            "kind": "experiment", "seed": 13, "execution": {"runner": "supervised"},
            "data": {"name": name, "train_size": 12, "validation_size": 6,
                     "test_size": 6, "dimension": 2, "num_classes": 2},
            "noise": {"name": "clean"}, "model": {"name": "feature_mlp", "width": 3},
            "loss": {"name": "ce"}, "loader": {"batch_size": 12, "num_workers": 0},
            "trainer": {"epochs": 2, "device": "cpu"}, "optimizer": {"name": "sgd", "lr": 0.01},
            "scheduler": {"name": "none"},
        }
        return ExperimentService(data_service=data_service), config

    def assert_training_source(self, run, source):
        manifest = json.loads((Path(run) / "data_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["splits"]["train"]["source"], source)

    def test_injected_adapters_control_actual_runs_without_polluting_default(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("synthetic_api_custom", "synthetic_binary_2d"):
                with self.subTest(name=name):
                    service, config = self._python_experiment(root, name)
                    target = root / name
                    self.assertEqual(service.preflight(config).name, "supervised")
                    self.assertFalse(target.exists())
                    self.assert_training_source(service.run(config, target), "injected")
            other, config = self._python_experiment(root, "synthetic_binary_2d", "other")
            self.assert_training_source(other.run(config, root / "other"), "other")
            default, config = self._python_experiment(root, "synthetic_binary_2d", isolated=False)
            self.assert_training_source(default.run(config, root / "default"), "deterministic_generator")

    def test_injected_service_survives_interruption_resume_and_sweep(self):
        from lnl_toolbox.training import run_sweep
        from lnl_toolbox.training.checkpoint import save_checkpoint

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            name = "synthetic_api_resume"
            service, config = self._python_experiment(root, name)
            run = root / "run"

            def interrupt_after_checkpoint(path, *args, **kwargs):
                save_checkpoint(path, *args, **kwargs)
                if Path(path).name == "best.pt":
                    raise RuntimeError("injected interruption")

            with patch("lnl_toolbox.training.experiment.save_checkpoint", side_effect=interrupt_after_checkpoint):
                with self.assertRaisesRegex(RuntimeError, "injected interruption"):
                    service.run(config, run)
            self.assertFalse((run / "final_metrics.json").exists())
            self.assertTrue((run / "last.pt").is_file())
            self.assert_training_source(run, "injected")
            before = (run / "data_manifest.json").read_bytes()
            different, _ = self._python_experiment(root, name, "different")
            with self.assertRaisesRegex(ValueError, "identity|data_manifest"):
                different.resume(run)
            self.assertEqual((run / "data_manifest.json").read_bytes(), before)
            self.assertEqual(service.resume(run), run)
            result_bytes = (run / "final_metrics.json").read_bytes()
            self.assertEqual(service.resume(run), run)
            self.assertEqual((run / "final_metrics.json").read_bytes(), result_bytes)
            self.assertEqual((run / "data_manifest.json").read_bytes(), before)

            sweep = run_sweep(config, [13, 14], output_dir=root / "sweep", service=service)
            self.assertEqual((sweep.completed, sweep.failed), (2, 0))
            runs = list((root / "sweep" / "runs").iterdir())
            self.assertEqual(len(runs), 2)
            for member in runs:
                self.assert_training_source(member, "injected")

    def test_nested_and_concurrent_execution_reject_and_release_binding(self):
        from lnl_toolbox.training.data_service import (
            DEFAULT_DATA_SERVICE, _execution_data_service,
        )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outer, config = self._python_experiment(root, "synthetic_api_outer")
            inner, inner_config = self._python_experiment(root, "synthetic_api_inner")

            def fail_during_execution(*args):
                self.assertIs(_execution_data_service(), outer.data_service)
                with self.assertRaisesRegex(RuntimeError, "Nested or concurrent"):
                    inner.run(inner_config, root / "nested")
                with ThreadPoolExecutor(max_workers=1) as executor:
                    result = executor.submit(inner.run, inner_config, root / "parallel")
                    with self.assertRaisesRegex(RuntimeError, "Nested or concurrent"):
                        result.result(timeout=5)
                    result = executor.submit(_execution_data_service)
                    with self.assertRaisesRegex(RuntimeError, "execution thread"):
                        result.result(timeout=5)
                raise ValueError("runner failed")

            with patch.object(RunnerSpec, "invoke", side_effect=fail_during_execution):
                with self.assertRaisesRegex(ValueError, "runner failed"):
                    outer.run(config, root / "outer")
            self.assertIs(_execution_data_service(), DEFAULT_DATA_SERVICE)
            self.assertFalse((root / "nested").exists())
            self.assertFalse((root / "parallel").exists())
            self.assert_training_source(inner.run(inner_config, root / "after"), "injected")

    def test_dual_t_evidence_prepares_with_explicit_service(self):
        from lnl_toolbox.training.dual_t_evidence_experiment import run_dual_t_evidence_experiment

        class EvidencePrepared(Exception):
            pass

        class InspectPreparation(DataService):
            def prepare_experiment_data(self, *args, **kwargs):
                super().prepare_experiment_data(*args, **kwargs)
                raise EvidencePrepared

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            service = InspectPreparation(
                DatasetRegistry((_Adapter(),)), LocalDatasetCatalog(root / "datasets.json"),
            )
            config = load_recipe_config(recipe_by_id("cifar10-dual-t-evidence-smoke"))
            config["data"].update(root=directory, validation_size=4, augment=False)
            with self.assertRaises(EvidencePrepared):
                run_dual_t_evidence_experiment(config, root / "evidence", data_service=service)
            self.assert_training_source(root / "evidence", "fixture")

    def test_web_split_repartitions_the_original_pool_and_keeps_test_separate(self) -> None:
        from lnl_toolbox.data.contracts import DataRequirements, DataRole
        from lnl_toolbox.training.data_service import prepare_experiment_data

        class PoolAdapter:
            name, aliases = "pool_fixture", ()

            def validate(self, spec):
                pass

            def load(self, spec, split, *, seed):
                indices = {"train": np.arange(90), "validation": np.arange(90, 100), "test": np.arange(20)}[split]
                labels = indices % 2
                return RawDatasetSplit(
                    np.column_stack((indices, indices)).astype(np.float32),
                    labels, indices, self.name, split, 2, clean_targets=labels,
                )

        registry = DatasetRegistry((PoolAdapter(),))
        requirements = DataRequirements(
            roles=frozenset({DataRole.TRAIN, DataRole.CLEAN_VALIDATION, DataRole.TEST}),
            validation_targets="clean", needs_noise_manifest=False,
        )
        with tempfile.TemporaryDirectory() as directory:
            initial = None
            for size in (20, 30, 20):
                config = {"data": {"name": "pool_fixture", "root": directory, "validation_size": size,
                                   "validation_split": {"source": "training_pool"}},
                          "loader": {"batch_size": 8, "num_workers": 0}}
                prepared = prepare_experiment_data(config, requirements=requirements,
                    run_dir=Path(directory) / str(size), seed=1, registry=registry)
                self.assertEqual(prepared.train_indices.size, 100 - size)
                self.assertEqual(prepared.validation_indices.size, size)
                self.assertFalse(np.intersect1d(prepared.train_indices, prepared.validation_indices).size)
                np.testing.assert_array_equal(np.sort(np.concatenate((prepared.train_indices, prepared.validation_indices))), np.arange(100))
                np.testing.assert_array_equal(prepared.dataset_for(DataRole.TEST).indices, np.arange(20))
                if size == 20:
                    if initial is not None:
                        np.testing.assert_array_equal(prepared.validation_indices, initial)
                    initial = prepared.validation_indices.copy()
            config["data"]["validation_size"] = 100
            with self.assertRaisesRegex(ValueError, "原始训练池"):
                prepare_experiment_data(config, requirements=requirements,
                    run_dir=Path(directory) / "invalid", seed=1, registry=registry)
            config["data"].pop("validation_size")
            config["data"].update(num_val=20, num_clean=5)
            config["trusted_validation"] = {"source": "official_generated"}
            trusted_requirements = DataRequirements(
                roles=requirements.roles | {DataRole.TRUSTED_VALIDATION},
                validation_targets="clean", needs_noise_manifest=False,
            )
            prepared = prepare_experiment_data(config, requirements=trusted_requirements,
                run_dir=Path(directory) / "trusted", seed=1, registry=registry)
            trusted = prepared.dataset_for(DataRole.TRUSTED_VALIDATION).indices
            self.assertEqual((prepared.train_indices.size, prepared.validation_indices.size, trusted.size), (75, 20, 5))
            self.assertFalse(np.intersect1d(trusted, prepared.train_indices).size)
            self.assertFalse(np.intersect1d(trusted, prepared.validation_indices).size)

    def test_registration_does_not_overwrite_the_web_validation_count(self) -> None:
        service = self.service.data_service
        service.register("registered-holdout", "cifar10", {
            "root": str(Path(self.temp.name) / "data"), "validation_size": 5,
            "validation_split": {"source": "native"},
        })
        config = {"data": {"name": "cifar10", "validation_size": 3,
                           "validation_split": {"source": "training_pool"}}}
        resolved = service.apply(config, "registered-holdout")
        self.assertEqual(resolved["data"]["validation_size"], 3)
        self.assertEqual(resolved["data"]["validation_split"]["source"], "training_pool")

    def test_web_synthetic_validation_is_a_holdout_not_additional_generated_data(self) -> None:
        from lnl_toolbox.data.contracts import DataRequirements, DataRole
        from lnl_toolbox.data.sources import SyntheticAdapter
        from lnl_toolbox.training.data_service import prepare_experiment_data

        registry = DatasetRegistry((SyntheticAdapter("synthetic_binary_2d"),))
        config = {"data": {"name": "synthetic_binary_2d", "train_size": 100,
                           "validation_size": 20, "test_size": 10,
                           "validation_split": {"source": "training_pool"}},
                  "loader": {"batch_size": 8, "num_workers": 0}}
        requirements = DataRequirements(
            roles=frozenset({DataRole.TRAIN, DataRole.CLEAN_VALIDATION, DataRole.TEST}),
            validation_targets="clean", needs_noise_manifest=False,
        )
        with tempfile.TemporaryDirectory() as directory:
            prepared = prepare_experiment_data(config, requirements=requirements,
                run_dir=directory, seed=1, registry=registry)
        self.assertEqual(prepared.train_indices.size, 80)
        self.assertEqual(prepared.validation_indices.size, 20)
        self.assertEqual(len(prepared.dataset_for(DataRole.TEST)), 10)
        spec = DataSpec.from_mapping(config["data"])
        original_test = registry.load(spec, "test", seed=1)
        config["data"]["validation_size"] = 30
        modified_test = registry.load(DataSpec.from_mapping(config["data"]), "test", seed=1)
        np.testing.assert_array_equal(original_test.global_indices, modified_test.global_indices)
        np.testing.assert_array_equal(original_test.inputs, modified_test.inputs)

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        data_root = root / "data"
        data_root.mkdir()
        data_service = DataService(
            registry=DatasetRegistry((_Adapter(),)),
            catalog=LocalDatasetCatalog(root / "catalog.json"),
        )
        data_service.register("local-cifar10", "cifar10", {"root": str(data_root)})
        self.service = ExperimentService(data_service=data_service)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_inspection_and_compatibility_use_read_only_data_contract(self) -> None:
        report = self.service.inspect_dataset("local-cifar10")
        self.assertEqual(report.status, "ready")
        config = {"data": {"name": "cifar10"}, "execution": {"runner": "supervised"}}
        result = self.service.resolve_method_compatibility("local-cifar10", config)
        self.assertIsNotNone(result.status)
        listed = self.service.list_config_compatibility("local-cifar10", {"fixture": config})
        self.assertEqual(listed[0][0], "fixture")

    def test_cal_external_artifact_requires_schema_and_clean_identity(self) -> None:
        root = Path(self.temp.name)
        artifact = root / "cal-labels.pt"
        clean = np.arange(20, dtype=np.int64) % 10
        noisy = clean.copy()
        noisy[0] = 1
        torch.save({"clean": torch.from_numpy(clean), "noisy": torch.from_numpy(noisy)}, artifact)
        config = {
            "seed": 0,
            "data": {"name": "cifar10"},
            "noise": {
                "path": str(artifact),
                "clean_key": "clean",
                "noisy_key": "noisy",
            },
        }
        value = self.service.data_service.validate_cal_external_labels(config)
        self.assertEqual(value["samples"], 20)
        self.assertEqual(
            value["clean_usage"], "identity_alignment_and_evaluation_only"
        )

        torch.save({"clean": torch.from_numpy(clean[::-1].copy()), "noisy": torch.from_numpy(noisy)}, artifact)
        with self.assertRaisesRegex(ValueError, "identity alignment"):
            self.service.data_service.validate_cal_external_labels(config)

        torch.save({"clean": torch.from_numpy(clean)}, artifact)
        with self.assertRaisesRegex(ValueError, "configured clean/noisy keys"):
            self.service.data_service.validate_cal_external_labels(config)

    def test_direct_run_rejects_missing_data_before_runner(self) -> None:
        root = Path(self.temp.name)
        config = {
            "execution": {"runner": "supervised"},
            "data": {"name": "cifar10", "root": str(root / "missing")},
        }
        output = root / "output"
        with patch.object(RunnerSpec, "invoke") as invoke:
            with self.assertRaisesRegex(FileNotFoundError, "data path does not exist"):
                self.service.run(config, output)
        invoke.assert_not_called()
        self.assertFalse(output.exists())

    def test_formal_execution_preserves_runner_arguments(self) -> None:
        root = Path(self.temp.name)
        config = {
            "execution": {"runner": "supervised"},
            "data": {"name": "cifar10", "root": str(root / "data")},
            "trainer": {"epochs": 3},
            "noise": {"name": "symmetric", "rate": 0.2},
        }
        expected = runtime_experiment_config({"kind": "experiment", **config})
        output = root / "output"
        run = root / "unfinished"
        run.mkdir()
        checkpoint = run / "last.pt"
        torch.save({"test_marker": "runner-owned checkpoint"}, checkpoint)
        checkpoint_before = checkpoint.read_bytes()
        (run / "resolved_config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
        with patch.object(RunnerSpec, "invoke", autospec=True, return_value=output) as invoke:
            self.assertEqual(self.service.run(config, output), output)
            runner, candidate, output_arg, resume_arg = invoke.call_args.args
            self.assertEqual(runner.name, "supervised")
            self.assertEqual((candidate, output_arg, resume_arg), (expected, output, None))
            invoke.reset_mock()
            from lnl_toolbox.cli.main import main

            # Historical RUN_DIR resume has no dependency on the live catalog.
            with patch("lnl_toolbox.catalog.recipe_by_id", side_effect=AssertionError("catalog lookup")), \
                 patch("lnl_toolbox.catalog.discover_recipes", side_effect=AssertionError("catalog discovery")), \
                 patch("lnl_toolbox.cli.main.ExperimentService", return_value=self.service):
                self.assertEqual(main(["resume", str(run)]), 0)
                runner, candidate, output_arg, resume_arg = invoke.call_args.args
                self.assertEqual(runner.name, "supervised")
                self.assertEqual((candidate, output_arg, resume_arg), (expected, run, checkpoint))
                invoke.reset_mock()
                self.assertEqual(main([
                    "run", "--config", str(run / "resolved_config.yaml"),
                    "--resume", str(checkpoint), "--output-dir", str(run),
                ]), 0)
            runner, candidate, output_arg, resume_arg = invoke.call_args.args
            self.assertEqual(runner.name, "supervised")
            self.assertEqual((candidate, output_arg, resume_arg), (expected, run, checkpoint))
        self.assertFalse(output.exists())
        self.assertEqual(checkpoint.read_bytes(), checkpoint_before)

    def test_run_and_unfinished_resume_refresh_replaced_artifact(self) -> None:
        root = Path(self.temp.name)
        config = load_recipe_config(recipe_by_id("cal-cifar10-reproduction"))
        config["data"] = {"name": "cifar10", "root": str(root / "data")}
        artifact = root / "labels.pt"
        clean = torch.arange(20) % 10
        config["noise"].update(path=str(artifact), clean_key="clean", noisy_key="noisy")
        run = root / "unfinished"
        run.mkdir()
        torch.save({"test_marker": "runner-owned checkpoint"}, run / "last.pt")
        (run / "resolved_config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
        before = {p.name: p.read_bytes() for p in run.iterdir()}
        for resume in (False, True):
            with self.subTest(resume=resume):
                torch.save({"clean": clean, "noisy": (clean + 1) % 10}, artifact)
                service = ExperimentService(data_service=self.service.data_service)
                service.preflight(config)
                torch.save({"clean": (clean + 1) % 10, "noisy": clean}, artifact)
                with patch.object(RunnerSpec, "invoke") as invoke:
                    with self.assertRaisesRegex(ValueError, "identity alignment"):
                        if resume:
                            service.resume(run)
                        else:
                            service.run(config, root / "output")
                invoke.assert_not_called()
        self.assertEqual({p.name: p.read_bytes() for p in run.iterdir()}, before)

    def test_completed_resume_does_not_revalidate_missing_data(self) -> None:
        root = Path(self.temp.name) / "completed"
        root.mkdir()
        (root / "resolved_config.yaml").write_text(
            yaml.safe_dump({"data": {"name": "cifar10", "root": str(root / "missing")}}),
            encoding="utf-8",
        )
        final = root / "final_metrics.json"
        final.write_text(json.dumps({"status": "completed", "completed": True}), encoding="utf-8")
        before = {p.name: p.read_bytes() for p in root.iterdir()}
        with patch.object(self.service, "preflight") as preflight, \
             patch.object(RunnerSpec, "invoke") as invoke, \
             patch("lnl_toolbox.catalog.recipe_by_id", side_effect=AssertionError("catalog lookup")), \
             patch("lnl_toolbox.catalog.discover_recipes", side_effect=AssertionError("catalog discovery")):
            self.assertEqual(self.service.resume(root), root.resolve())
        preflight.assert_not_called()
        invoke.assert_not_called()
        self.assertEqual({p.name: p.read_bytes() for p in root.iterdir()}, before)


if __name__ == "__main__":
    unittest.main()
