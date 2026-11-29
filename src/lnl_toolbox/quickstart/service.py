from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from threading import RLock
from typing import Any, Mapping
import uuid

from lnl_toolbox.catalog import discover_recipes, find_paper, load_catalog, load_recipe_config
from lnl_toolbox.data.probe import DatasetProbeResult, probe_dataset_path, suggest_dataset_alias
from lnl_toolbox.data.archive import extract_dataset_archive
from lnl_toolbox.data.registry import training_pool_size
from lnl_toolbox.data.profile import KnowledgeState, NoiseOrigin, resolve_dataset_capabilities
from lnl_toolbox.noise.quickstart_catalog import quick_start_noise_specs, visible_synthetic_noise_specs
from lnl_toolbox.training.compatibility import CompatibilityStatus
from lnl_toolbox.training.data_service import DEFAULT_DATA_SERVICE, DataService
from lnl_toolbox.training.runners import resolve_runner
from lnl_toolbox.training.service import ExperimentService

from .models import (
    QuickStartDatasetSummary,
    QuickStartMethodOption,
    QuickStartNoiseSelection,
    QuickStartPlan,
)
from .templates import MethodTemplate, adapt_method_template, find_exact_reproduction, method_template_for_paper, reference_train_size


class _CachedDatasetService:
    """Provide one local-dataset overlay without rereading the catalog per paper."""

    _SOURCE_KEYS = {"root", "path", "noise_path", "labels_path", "annotation_root"}

    def __init__(self, service: DataService, alias: str) -> None:
        self._service = service
        self._alias = alias
        applied = service.apply({}, alias)
        self._data = dict(applied.get("data", {}) or {})
        self._local_dataset = dict(applied.get("local_dataset", {}) or {})

    def apply(self, config: Mapping[str, Any], alias: object) -> dict[str, Any]:
        if str(alias) != self._alias:
            return self._service.apply(config, alias)
        result = deepcopy(dict(config))
        data = dict(result.get("data", {}) or {})
        for key in self._SOURCE_KEYS:
            data.pop(key, None)
        data.update(self._data)
        result["data"] = data
        result["local_dataset"] = dict(self._local_dataset)
        return result


def _split_size(profile, name: str) -> int | None:
    if profile is None:
        return None
    return dict(profile.sample_counts_by_split).get(name)


def _epoch_details(config: Mapping[str, Any]) -> tuple[str, ...]:
    values: list[str] = []

    def visit(value: object, path: tuple[str, ...] = ()) -> None:
        if not isinstance(value, Mapping):
            return
        for key, child in value.items():
            child_path = path + (str(key),)
            if str(key) in {"epochs", "max_epochs", "num_epochs"} and not isinstance(child, Mapping):
                values.append(f"{'.'.join(child_path)}={child}")
            else:
                visit(child, child_path)

    visit(config)
    return tuple(values)


class QuickStartService:
    def __init__(
        self,
        data_service: DataService | None = None,
        *,
        artifact_root: str | Path | None = None,
    ) -> None:
        self.data_service = data_service or DEFAULT_DATA_SERVICE
        self.experiment_service = ExperimentService(data_service=self.data_service)
        self.artifact_root = Path(artifact_root or "artifacts/web-quick-start").expanduser().resolve()
        self._method_cache: dict[str, tuple[QuickStartMethodOption, ...]] = {}
        self._method_cache_lock = RLock()
        self._template_cache: dict[str, object] = {}
        self._recipe_cache: dict[str, object] | None = None

    def _recipes(self) -> dict[str, object]:
        with self._method_cache_lock:
            if self._recipe_cache is None:
                self._recipe_cache = {
                    item.id: item
                    for item in discover_recipes(include_conditional=True)
                }
            return self._recipe_cache

    def _template(self, paper, recipes: Mapping[str, object]) -> MethodTemplate:
        with self._method_cache_lock:
            cached = self._template_cache.get(paper.id)
        if cached is not None:
            return cached  # type: ignore[return-value]
        selected = next(
            (item for item in paper.configs if item.profile == "reproduction"),
            None,
        )
        if selected is None:
            raise ValueError(f"paper {paper.id!r} has no formal reproduction recipe")
        recipe = recipes.get(selected.recipe_id)
        if recipe is None:
            raise ValueError(f"unknown recipe {selected.recipe_id!r}")
        template = MethodTemplate(
            paper.id, selected.recipe_id, recipe, load_recipe_config(recipe)
        )
        with self._method_cache_lock:
            self._template_cache[paper.id] = template
        return template

    def probe(self, path: str) -> DatasetProbeResult:
        return probe_dataset_path(path, data_service=self.data_service)

    @staticmethod
    def _require_ready_report(report, alias: str):
        """Stop the Quick Start flow before it consumes an incomplete inspect."""

        if report.status != "ready":
            raise ValueError(report.error or f"dataset inspect failed: {alias}")
        if report.profile is None:
            raise ValueError(f"dataset profile is unavailable after inspect: {alias}")
        return report

    def _accepted_report(self, alias: str):
        """Use the profile established at registration without reopening sample files."""
        return self._require_ready_report(self.data_service.status(alias), alias)

    def _accepted_capabilities(self, alias: str, report):
        return resolve_dataset_capabilities(
            report.profile, self.data_service.declarations(alias)
        )

    @staticmethod
    def _summary(alias: str, report) -> QuickStartDatasetSummary:
        profile = report.profile
        noise = profile.noise if profile is not None else None
        return QuickStartDatasetSummary(
            alias=alias,
            adapter=report.adapter,
            path=report.location,
            display_name=(profile.dataset if profile is not None else report.adapter),
            num_classes=report.classes,
            train_size=report.train_samples,
            training_pool_size=training_pool_size(report.adapter, dict(profile.sample_counts_by_split)) if profile is not None else report.train_samples,
            validation_size=_split_size(profile, "validation"),
            test_size=report.test_samples,
            noise_status="unknown" if noise is None else noise.status.value,
            noise_origin="unknown" if noise is None else noise.origin.value,
            clean_train_labels=(
                "unknown" if profile is None else profile.clean_train_labels.value
            ),
        )

    def register_and_inspect(
        self,
        path: str,
        *,
        selected_adapter: str | None = None,
    ) -> QuickStartDatasetSummary | DatasetProbeResult:
        result = self.probe(path)
        if result.status == "already_registered":
            assert result.existing_alias is not None
            report = self.data_service.status(result.existing_alias)
            if report.status != "ready" or report.profile is None:
                report = self.data_service.inspect(result.existing_alias)
            report = self._require_ready_report(report, result.existing_alias)
            return self._summary(result.existing_alias, report)
        candidates = list(result.candidates)
        if selected_adapter is not None:
            candidates = [item for item in candidates if item.adapter == selected_adapter]
        if result.status == "ambiguous" and len(candidates) != 1:
            return result
        if len(candidates) != 1:
            return DatasetProbeResult(result.path, "unsupported", tuple(candidates))
        candidate = candidates[0]
        candidate_data = dict(candidate.data)
        if candidate_data.get("source_archive"):
            unpacked = extract_dataset_archive(Path(candidate_data["source_archive"]), self.artifact_root / "datasets" / "unpacked")
            inner_root = unpacked / candidate_data.pop("archive_subdir")
            recognized = probe_dataset_path(inner_root, data_service=self.data_service)
            if recognized.status == "already_registered":
                return self._summary(recognized.existing_alias, self._accepted_report(recognized.existing_alias))
            matches = [c for c in recognized.candidates if c.adapter == candidate.adapter]
            if len(matches) != 1:
                raise ValueError("unpacked dataset does not match the selected format")
            candidate_data = {**matches[0].data, "source_archive": str(Path(path).resolve())}
        aliases = [record.alias for record in self.data_service.catalog.records()]
        alias = suggest_dataset_alias(candidate.adapter, result.path, aliases)
        self.data_service.register(alias, candidate.adapter, candidate_data)
        with self._method_cache_lock:
            self._method_cache.clear()
            self._template_cache.clear()
        report = self._require_ready_report(self.data_service.inspect(alias), alias)
        return self._summary(alias, report)

    def noise_options(self, dataset_alias: str) -> dict[str, object]:
        report = self._accepted_report(dataset_alias)
        capabilities = self._accepted_capabilities(dataset_alias, report)
        facts = {
            "noise_status": capabilities.noise_status.value,
            "noise_origin": capabilities.noise_origin.value,
            "clean_train_labels": capabilities.clean_train_labels.value,
            "noise_rate": capabilities.noise_rate.to_dict(),
            "status_source": (
                "inspected" if not self.data_service.declarations(dataset_alias).noise_override
                and report.profile.noise.status == capabilities.noise_status
                and capabilities.noise_status.value != "unknown" else "declared"
            ),
        }
        if capabilities.noise_status.value == "noisy":
            return {
                **facts,
                "dataset_state": "native" if capabilities.noise_origin is NoiseOrigin.NATIVE else "noisy",
                "requires_confirmation": False,
                "options": [{"key": "native", "label": "使用数据集原始 noisy labels"}],
            }
        if capabilities.noise_status.value == "unknown":
            return {
                **facts,
                "dataset_state": "unknown",
                "requires_confirmation": True,
                "options": [{"key": "clean", "label": "保持当前标签"}],
            }
        return {
            **facts,
            "dataset_state": "clean",
            "requires_confirmation": False,
            "options": [
                {"key": item.key, "label": item.label, "description": item.description, "requires_rate": item.requires_rate}
                for item in quick_start_noise_specs()
                if item.key == "clean" or item in visible_synthetic_noise_specs()
                or item.visible and item.category == "external"
            ] + ([{"key": "binary_asymmetric_rcn", "label": "二分类非对称噪声", "description": "分别设置正类与负类标签翻转概率。", "requires_rate": False}]
                 if report.classes == 2 else []),
        }

    @staticmethod
    def _status(result) -> str:
        if result.status is CompatibilityStatus.COMPATIBLE:
            return "ready"
        if result.status is CompatibilityStatus.COMPATIBLE_WITH_REQUIREMENTS:
            return "needs_input"
        return "unsupported"

    def method_options(
        self,
        dataset_alias: str,
        noise_selection: QuickStartNoiseSelection,
    ) -> tuple[QuickStartMethodOption, ...]:
        report = self._accepted_report(dataset_alias)
        capabilities = self._accepted_capabilities(dataset_alias, report)
        cache_key = json.dumps({
            "dataset": dataset_alias,
            "profile_fingerprint": report.profile.fingerprint,
            "capabilities": capabilities.to_dict(),
            "noise": noise_selection.to_dict(),
        }, sort_keys=True)
        with self._method_cache_lock:
            cached = self._method_cache.get(cache_key)
        if cached is not None:
            return cached

        profile_data = report.profile.to_dict()
        dataset_service = _CachedDatasetService(self.data_service, dataset_alias)
        recipes, papers = load_catalog()
        prepared: list[
            tuple[
                object,
                object | None,
                Mapping[str, Any] | None,
                tuple[str, ...] | None,
                tuple[str, ...] | None,
            ]
        ] = []
        compatibility_configs: dict[str, Mapping[str, Any]] = {}
        for paper in papers:
            try:
                template = self._template(paper, recipes)
                candidate = adapt_method_template(
                    template.config,
                    dataset_alias=dataset_alias,
                    dataset_profile=profile_data,
                    noise_selection=noise_selection,
                    data_service=dataset_service,
                    method_inputs=(
                        {"noise_rate_prior": capabilities.noise_rate.value}
                        if noise_selection.kind == "native" and capabilities.noise_rate.value is not None
                        else None
                    ),
                )
                prepared.append((paper, template, candidate, None, None))
                compatibility_configs[paper.id] = candidate
            except Exception as exc:
                prepared.append((paper, None, None, (str(exc),), None))

        results: dict[str, object] = {}
        if compatibility_configs:
            try:
                batch = self.experiment_service.list_config_compatibility(
                    dataset_alias, compatibility_configs,
                    dataset_capabilities=capabilities,
                )
                results = dict(batch)
            except Exception:
                # Keep failures isolated so one malformed paper does not hide all methods.
                for paper_id, candidate in compatibility_configs.items():
                    try:
                        results[paper_id] = self.experiment_service.list_config_compatibility(
                            dataset_alias, {paper_id: candidate},
                            dataset_capabilities=capabilities,
                        )[0][1]
                    except Exception as exc:
                        results[paper_id] = exc

        options: list[QuickStartMethodOption] = []
        for paper, template, candidate, error, class_space_problems in prepared:
            if error is not None:
                options.append(QuickStartMethodOption(
                    paper.id, paper.acronym, paper.title, paper.summary, paper.venue, paper.year,
                    "metadata_error", error, (), None, None, None, (),
                ))
                continue
            assert template is not None and candidate is not None
            if class_space_problems is not None:
                options.append(QuickStartMethodOption(
                    paper.id, paper.acronym, paper.title, paper.summary,
                    paper.venue, paper.year, "unsupported",
                    class_space_problems, (), template.recipe_id,
                    "toolbox_adapted", candidate, (),
                ))
                continue
            result = results.get(paper.id)
            if isinstance(result, Exception) or result is None:
                reason = str(result) if isinstance(result, Exception) else "兼容性检查未返回结果"
                options.append(QuickStartMethodOption(
                    paper.id, paper.acronym, paper.title, paper.summary, paper.venue, paper.year,
                    "metadata_error", (reason,), (), template.recipe_id,
                    "toolbox_adapted", candidate, (),
                ))
                continue
            status = self._status(result)
            reasons = tuple(item.message for item in result.reasons)
            if status == "ready":
                try:
                    self.experiment_service.preflight(candidate, check_data=False)
                except Exception as exc:
                    status = "unsupported"
                    reasons = (*reasons, str(exc))
            options.append(QuickStartMethodOption(
                paper.id, paper.acronym, paper.title, paper.summary, paper.venue, paper.year,
                status,
                reasons,
                tuple(result.required_user_inputs),
                template.recipe_id,
                "paper_reproduction" if find_exact_reproduction(
                    paper,
                    dataset_adapter=str(profile_data.get("adapter", "")),
                    noise_selection=noise_selection,
                    recipes=recipes,
                ) else "toolbox_adapted",
                candidate,
                tuple(result.required_input_paths),
            ))
        final = tuple(options)
        with self._method_cache_lock:
            self._method_cache[cache_key] = final
        return final

    @staticmethod
    def _plan_id(dataset_alias: str, paper_id: str) -> str:
        return f"{dataset_alias}-{paper_id}-{uuid.uuid4().hex[:10]}"

    @staticmethod
    def _external_label_summary(config: Mapping[str, Any]) -> tuple[str, ...]:
        noise = config.get("noise") or {}
        if noise.get("name") != "external_torch":
            return ()
        import numpy as np
        import torch

        payload = torch.load(Path(str(noise["path"])), map_location="cpu", weights_only=True)
        clean = np.asarray(payload[noise["clean_key"]])
        observed = np.asarray(payload[noise["noisy_key"]])
        if clean.ndim != 1 or clean.shape != observed.shape or not clean.size:
            raise ValueError("External labels must be non-empty aligned vectors")
        rate = float(np.mean(clean != observed))
        return (f"外部标签：{clean.size} 行，实测噪声率 {rate:.3f}",)

    def build_plan(
        self,
        *,
        dataset_alias: str,
        noise_selection: QuickStartNoiseSelection,
        paper_id: str,
        user_inputs: Mapping[str, object] | None = None,
    ) -> QuickStartPlan:
        recipes, papers = load_catalog()
        paper = find_paper(paper_id, papers)
        report = self._accepted_report(dataset_alias)
        capabilities = self._accepted_capabilities(dataset_alias, report)
        profile = report.profile
        profile_data = profile.to_dict()
        exact = find_exact_reproduction(
            paper,
            dataset_adapter=str(profile_data.get("adapter", "")),
            noise_selection=noise_selection,
            recipes=recipes,
        )
        if exact is not None:
            exact_config = load_recipe_config(recipes[exact])
            original_count = reference_train_size(exact_config)
            if original_count is not None and training_pool_size(report.adapter, dict(profile.sample_counts_by_split)) != original_count:
                exact = None
        if exact is not None:
            plan_id = self._plan_id(dataset_alias, paper.id)
            config = self.data_service.apply(
                exact_config, dataset_alias
            )
            output_dir = self.artifact_root / "runs" / plan_id
            result = self.experiment_service.list_config_compatibility(
                dataset_alias, {paper.id: config},
                dataset_capabilities=capabilities,
            )[0][1]
            status = self._status(result)
            details = tuple(item.message for item in result.reasons)
            if status != "ready":
                return QuickStartPlan(
                    plan_id, dataset_alias, paper.id, paper.acronym,
                    noise_selection, "paper_reproduction", exact, None, status,
                    tuple(result.required_user_inputs),
                    summary="正式复现配置与当前数据集不兼容或仍需补充输入。",
                    details=details,
                )
            try:
                self.experiment_service.preflight(config, check_data=False)
            except Exception as exc:
                return QuickStartPlan(
                    plan_id, dataset_alias, paper.id, paper.acronym,
                    noise_selection, "paper_reproduction", exact, None,
                    "unsupported", (),
                    summary="正式复现配置未通过训练前检查。",
                    details=(str(exc),),
                )
            details = tuple(f"训练轮次：{item}" for item in _epoch_details(config)) + (
                f"输出目录：{output_dir}",
            )
            return QuickStartPlan(
                plan_id, dataset_alias, paper.id, paper.acronym,
                noise_selection, "paper_reproduction", exact, None, "ready", (),
                f"lnl run --recipe {exact} --data {dataset_alias} --output-dir {output_dir} --check-data",
                f"lnl run --recipe {exact} --data {dataset_alias} --output-dir {output_dir} --dry-run --check-data",
                "条件完全匹配正式论文复现配置。",
                details=details,
            )
        template = method_template_for_paper(paper, recipes=recipes)
        candidate = adapt_method_template(
            template.config,
            dataset_alias=dataset_alias,
            dataset_profile=profile_data,
            noise_selection=noise_selection,
            data_service=self.data_service,
            method_inputs={
                **({"noise_rate_prior": capabilities.noise_rate.value}
                   if noise_selection.kind == "native" and capabilities.noise_rate.value is not None
                   else {}),
                **dict(user_inputs or {}),
            },
        )
        result = self.experiment_service.list_config_compatibility(
            dataset_alias, {paper.id: candidate},
            dataset_capabilities=capabilities,
        )[0][1]
        status = self._status(result)
        details = tuple(item.message for item in result.reasons)
        plan_id = self._plan_id(dataset_alias, paper.id)
        if status != "ready":
            return QuickStartPlan(
                plan_id, dataset_alias, paper.id, paper.acronym, noise_selection,
                "toolbox_adapted", None, None, status, tuple(result.required_user_inputs),
                summary="当前方法需要补充输入或不适用于该数据集。", details=details,
            )

        try:
            self.experiment_service.preflight(candidate, check_data=False)
            details += self._external_label_summary(candidate)
        except Exception as exc:
            return QuickStartPlan(
                plan_id, dataset_alias, paper.id, paper.acronym, noise_selection,
                "toolbox_adapted", None, None, "unsupported", (),
                summary="适配配置未通过训练前检查。", details=(str(exc),),
            )
        self.artifact_root.joinpath("configs").mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        stem = f"{stamp}-{plan_id}-{noise_selection.key}"
        config_path = self.artifact_root / "configs" / f"{stem}.yaml"
        provenance_path = config_path.with_suffix(".json")
        output_dir = self.artifact_root / "runs" / plan_id
        import yaml

        config_path.write_text(yaml.safe_dump(candidate, sort_keys=False), encoding="utf-8")
        provenance_path.write_text(json.dumps({
            "kind": "toolbox_adapted",
            "dataset_alias": dataset_alias,
            "paper_id": paper.id,
            "base_recipe": template.recipe_id,
            "noise": noise_selection.to_dict(),
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        return QuickStartPlan(
            plan_id, dataset_alias, paper.id, paper.acronym, noise_selection,
            "toolbox_adapted", None, str(config_path), "ready", (),
            f"lnl run --config {config_path} --output-dir {output_dir} --check-data",
            f"lnl run --config {config_path} --output-dir {output_dir} --dry-run --check-data",
            "基于现有方法模板生成的 Toolbox 适配配置，不等同于论文原始复现。",
            str(provenance_path), details + tuple(
                f"训练轮次：{item}" for item in _epoch_details(candidate)
            ) + (f"输出目录：{output_dir}",),
        )


__all__ = ["QuickStartService"]
