"""Draft editor for effective, already resolved experiment configurations."""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path

from lnl_toolbox.core.config_overrides import parse_override_value
from lnl_toolbox.parameters import _config_method, _field_map, _coerce_patch_value, prepare_parameter_draft


class PaperDraft:
    def __init__(self, config: Mapping[str, object], *, recipe: str = "",
                 dataset_profile: dict[str, object] | None = None) -> None:
        self.config = dict(config)
        self.method = _config_method(self.config, recipe)
        self.recipe = recipe
        self.dataset_profile = dataset_profile
        self.fields = {path: field for path, field in
                       _field_map(self.config, self.method, dataset_profile=dataset_profile).items()
                       if field.get("editable") and field.get("visible") is not False}
        self._edits: dict[str, object] = {}
        self.repartition_validation = False
        self._history: list[tuple[dict[str, object], bool]] = []

    def edit(self, path: str, value: str) -> None:
        if path not in self.fields:
            raise ValueError(f"not an editable parameter: {path}")
        field = self.fields[path]
        if field["kind"] in {"string", "text"}:
            parsed = value.strip()
        elif field["kind"] in {"list", "object"}:
            parsed = json.loads(value)
        else:
            parsed = parse_override_value(value)
        parsed = _coerce_patch_value(field, parsed)
        self._remember()
        self._edits[path] = parsed

    def _remember(self) -> None:
        self._history.append((dict(self._edits), self.repartition_validation))

    def select_validation_pool(self, enabled: bool) -> None:
        if enabled != self.repartition_validation:
            self._remember()
            self.repartition_validation = enabled

    def undo(self) -> None:
        if self._history:
            self._edits, self.repartition_validation = self._history.pop()

    @property
    def argv(self) -> list[str]:
        return [token for key, value in self._edits.items()
                for token in ("--set", f"{key}={value if isinstance(value, str) else json.dumps(value, separators=(',', ':'))}")]

    def effective(self, *, for_review: bool = False, acknowledge_paper_impact: bool = False) -> dict:
        return prepare_parameter_draft(
            self.config, source_method=self.method, recipe_id=self.recipe,
            patches=[{"path": path, "value": value} for path, value in self._edits.items()],
            for_review=for_review, acknowledge_paper_impact=acknowledge_paper_impact,
            repartition_validation=self.repartition_validation,
            dataset_profile=self.dataset_profile,
        )


def save_paper_draft(config, assignments, output: Path, *, recipe: str = "") -> Path:
    """Apply the terminal draft and publish a new, validated YAML without overwrites."""
    import yaml
    draft = PaperDraft(config, recipe=recipe)
    for assignment in assignments:
        path, separator, value = assignment.partition("=")
        if not separator:
            raise ValueError("expected PATH=VALUE")
        draft.edit(path.strip(), value)
    effective = draft.effective(acknowledge_paper_impact=True)
    output = output.expanduser().resolve()
    if output.suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError("draft output must be a YAML path")
    original = yaml.safe_dump(effective, sort_keys=False, allow_unicode=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(original)
    return output
