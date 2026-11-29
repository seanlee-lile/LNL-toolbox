"""Terminal entry for the same data-first planner used by Web Quick Start."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from lnl_toolbox.cli.paper_editor import PaperDraft, edit_interactively
from lnl_toolbox.cli.i18n import text
from lnl_toolbox.noise.quickstart_catalog import quick_start_noise_spec
from lnl_toolbox.quickstart.models import QuickStartNoiseSelection
from lnl_toolbox.quickstart.service import QuickStartService


def _terminal_read(prompt: str) -> str:
    if sys.platform != "win32" or not sys.stdin.isatty() or not sys.stdout.isatty():
        return input(prompt)
    import msvcrt

    print(prompt, end="", flush=True)
    value: list[str] = []
    while True:
        key = msvcrt.getwch()
        if key in {"\x00", "\xe0"}:
            if msvcrt.getwch() == "K" and not value:
                print()
                return "back"
        elif key == "\x1b":
            print()
            return "back"
        elif key in {"\x03", "\x1a"}:
            raise KeyboardInterrupt
        elif key == "\r":
            print()
            return "".join(value)
        elif key == "\b":
            if value:
                value.pop()
                print("\b \b", end="", flush=True)
        elif key.isprintable():
            value.append(key)
            print(key, end="", flush=True)


def _noise(service, dataset, read, write):
    options = {row["key"]: row for row in service.noise_options(dataset)["options"]}
    write("2/5 Noise: " + ", ".join(options))
    key = read("Noise key (back/q): ").strip()
    if key in {"back", "q"}:
        return key
    if key not in options:
        raise ValueError(f"unknown noise choice: {key}")
    if key in {"native", "clean"}:
        return QuickStartNoiseSelection(key, key)
    entry = quick_start_noise_spec(key)
    if key == "external_torch":
        path = read("External label path: ").strip()
        return QuickStartNoiseSelection("external", key, path=path)
    if key == "binary_asymmetric_rcn":
        positive = float(read("Positive label flip probability: "))
        negative = float(read("Negative label flip probability: "))
        return QuickStartNoiseSelection("synthetic", key, seed=1,
                                        rho_positive=positive, rho_negative=negative)
    if entry.category != "synthetic":
        raise ValueError(f"unsupported terminal noise option: {key}")
    rate = float(read("Noise rate: ")) if entry.requires_rate else None
    matrix = None
    if key == "class_conditional":
        raw = json.loads(read("Transition matrix as JSON rows: "))
        if not isinstance(raw, list) or any(not isinstance(row, list) for row in raw):
            raise ValueError("transition matrix must be a JSON list of rows")
        matrix = tuple(tuple(float(value) for value in row) for row in raw)
    return QuickStartNoiseSelection("synthetic", key, rate=rate, seed=1, transition_matrix=matrix)


def start(*, service=None, read=None, write=print, dispatch=None, dry_run=False, guided=None) -> int:
    from lnl_toolbox.cli.main import _load_source, build_parser, main

    service = service or QuickStartService()
    if guided is None:
        guided = read is None and sys.stdin.isatty() and sys.stdout.isatty()
    read = read or _terminal_read
    step, dataset, noise, plan, draft = 0, "", None, None, None
    draft_selection = None
    argv: list[str] = []
    while True:
        try:
            if step == 0:
                rows = service.data_service.list_datasets()
                write("1/5 Dataset aliases: " + ", ".join(row.name for row in rows))
                dataset = read(text("已登记数据集（new 登记，q 退出）：", "Dataset alias (new to register, q to quit): ")).strip()
                if dataset == "new":
                    path = read(text("数据目录或压缩包：", "Dataset directory or archive: ")).strip()
                    result = service.register_and_inspect(path)
                    if getattr(result, "status", None) == "ambiguous":
                        write(", ".join(item.adapter for item in result.candidates))
                        adapter = read(text("选择适配器：", "Choose adapter: ")).strip()
                        result = service.register_and_inspect(path, selected_adapter=adapter)
                    dataset = getattr(result, "alias", "")
                    if not dataset:
                        raise ValueError(f"Could not recognize dataset: {path}")
                if dataset in {"q", "back"}:
                    return 0
                service.noise_options(dataset)
            elif step == 1:
                noise = _noise(service, dataset, read, write)
                if noise == "q":
                    return 0
                if noise == "back":
                    step -= 1
                    continue
                if guided:
                    raw_seed = read(text("实验随机种子 [1]：", "Experiment seed [1]: ")).strip()
                    if raw_seed == "back":
                        step -= 1
                        continue
                    if raw_seed == "q":
                        return 0
                    seed = int(raw_seed or 1)
                    if seed < 0:
                        raise ValueError("Experiment seed must be nonnegative")
                    noise = replace(noise, seed=seed)
            elif step == 2:
                options = {entry.paper_id: entry for entry in service.method_options(dataset, noise)
                           if entry.status in {"ready", "needs_input"}}
                write("3/5 Methods: " + ", ".join(options))
                paper = read("Paper ID (back/q): ").strip()
                if paper == "q":
                    return 0
                if paper == "back":
                    step -= 1
                    continue
                if paper not in options:
                    raise ValueError(f"method is not available: {paper}")
                user_inputs = {}
                option = options[paper]
                if option.status == "needs_input":
                    write("Required inputs: " + ", ".join(option.required_user_inputs))
                    raw = read("Method inputs (JSON object, back/q): ").strip()
                    if raw == "back":
                        step -= 1
                        continue
                    if raw == "q":
                        return 0
                    user_inputs = json.loads(raw)
                    if not isinstance(user_inputs, dict):
                        raise ValueError("method inputs must be a JSON object")
                plan = service.build_plan(dataset_alias=dataset, noise_selection=noise, paper_id=paper,
                                          user_inputs=user_inputs)
                if plan.status != "ready":
                    raise ValueError("; ".join([plan.summary, *plan.required_user_inputs, *plan.details]))
                if plan.recipe_id:
                    argv = ["run", "--recipe", plan.recipe_id, "--data", dataset]
                elif plan.generated_config_path:
                    argv = ["run", "--config", plan.generated_config_path]
                else:
                    raise ValueError("ready plan has no experiment configuration")
                if Path(plan.plan_id).name != plan.plan_id:
                    raise ValueError("invalid Quick Start plan ID")
                argv += ["--output-dir", str(service.artifact_root / "runs" / plan.plan_id)]
                draft_argv = ["run", "--recipe", plan.recipe_id] if plan.recipe_id else argv
                config, _, _, project = _load_source(build_parser().parse_args(draft_argv))
                status = getattr(service.data_service, "status", None)
                profile = getattr(status(dataset), "profile", None) if status else None
                selection = (dataset, noise, paper, user_inputs)
                if selection != draft_selection or draft.config != config:
                    draft = PaperDraft(config, recipe=plan.recipe_id or getattr(option, "recipe_id", ""),
                                       dataset_profile=profile.to_dict() if profile else None)
                    draft_selection = selection
                from lnl_toolbox.parameters import _input_spec_suggestions
                hints = _input_spec_suggestions(draft.dataset_profile)
                if hints:
                    write("Dataset input suggestions (not applied): " + json.dumps(hints))
                for field in draft.fields.values():
                    if field["path"].endswith(("model.name", "scheduler.name")) and field.get("choices"):
                        write(f"{field['path']}: " + ", ".join(choice["value"] for choice in field["choices"]))
            elif step == 3:
                if guided:
                    step = 4 if edit_interactively(draft) else 2
                    continue
                write("4/5 Draft fields: " + ", ".join(draft.fields))
                command = read("path=value, split training_pool, split preserve, undo, back, q, or Enter to review: ").strip()
                if command == "q":
                    return 0
                if command == "back":
                    step -= 1
                    continue
                if command == "undo":
                    draft.undo()
                    continue
                if command in {"split training_pool", "split preserve"}:
                    draft.select_validation_pool(command == "split training_pool")
                    continue
                if command:
                    path, separator, value = command.partition("=")
                    if not separator:
                        raise ValueError("expected path=value")
                    draft.edit(path.strip(), value)
                    continue
            else:
                write("5/5 Review: " + plan.summary)
                write("Draft overrides: " + ", ".join(draft.argv[1::2]))
                with TemporaryDirectory(prefix="lnl-start-") as directory:
                    command_argv = argv
                    seed_changed = guided and noise.seed != draft.config.get("seed")
                    if draft.argv or draft.repartition_validation or seed_changed:
                        import yaml
                        from lnl_toolbox.parameters import draft_review_details

                        effective = draft.effective(for_review=True)
                        review = draft_review_details(draft.config, effective)
                        if review["validation_before"] != review["validation_after"]:
                            write(f"Validation split: {review['validation_before']} -> {review['validation_after']}")
                        for change in review["paper_changes"]:
                            write(f"Paper parameter {change['path']}: {change['changed_from']} -> {change['value']}")
                        if review["requires_paper_ack"] and not dry_run:
                            if read("Type accept to acknowledge the paper changes, or Enter to return: ").strip() != "accept":
                                step = 3
                                continue
                            effective = draft.effective(acknowledge_paper_impact=True)
                        if seed_changed:
                            effective["seed"] = noise.seed
                            if noise.kind == "synthetic":
                                effective.setdefault("noise", {})["seed"] = noise.seed
                        path = Path(directory) / "reviewed.yaml"
                        path.write_text(yaml.safe_dump(effective, sort_keys=False, allow_unicode=True), encoding="utf-8")
                        command_argv = ["run", "--config", str(path), "--project-root", str(project), *argv[-2:]]
                        if plan.recipe_id:
                            command_argv.extend(("--data", dataset))
                    def run_command(command):
                        if dispatch is not None:
                            return dispatch(command)
                        return main(command, _reviewed_recipe=plan.recipe_id)

                    if run_command([*command_argv, "--dry-run", "--check-data", "--review"]) != 0:
                        step -= 1
                        continue
                    if dry_run:
                        return 0
                    answer = read("Type run to start, back to edit, or q to quit: ").strip()
                    if answer == "back":
                        step -= 1
                        continue
                    return run_command(command_argv) if answer == "run" else 0
            step += 1
        except (KeyboardInterrupt, EOFError):
            return 0
        except (OSError, TypeError, ValueError) as exc:
            write(str(exc))
            if step == 4:
                step = 3
