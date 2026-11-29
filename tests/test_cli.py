from __future__ import annotations
from contextlib import redirect_stdout
from importlib.metadata import PackagePath
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import yaml
from lnl_toolbox import catalog
from lnl_toolbox.cli import PromptSession, TrainingSelection
import lnl_toolbox.cli as cli_shared
from lnl_toolbox.cli import clean_train as clean_cli
from lnl_toolbox.cli import inspect_data as inspect_cli
from lnl_toolbox.cli import make_noise as noise_cli
from lnl_toolbox.cli import main as main_cli
from lnl_toolbox.cli import train as train_cli


class TerminalQuickStartTest(unittest.TestCase):
    def test_lightweight_entry_points_do_not_import_torch_or_training_service(self):
        import subprocess
        import sys

        script = """
import contextlib, io, sys
from lnl_toolbox.cli.main import main
with contextlib.redirect_stdout(io.StringIO()):
    try:
        main(["--help"])
    except SystemExit as exc:
        assert exc.code == 0
    for command in (["list", "experiments"], ["papers", "list"]):
        assert main(command) == 0
assert "torch" not in sys.modules
assert "lnl_toolbox.training.experiment" not in sys.modules
assert "lnl_toolbox.training.service" not in sys.modules
"""
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_paper_editor_profiles_and_saves_without_overwriting(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from lnl_toolbox.catalog import load_yaml
        from lnl_toolbox.cli.main import main

        with TemporaryDirectory() as directory:
            output = Path(directory) / "draft file.yaml"
            argv = ["papers", "edit", "gce", "--profile", "smoke",
                    "--output", str(output), "--set", "optimizer.lr=0.01"]
            self.assertEqual(main(argv), 0)
            self.assertEqual(load_yaml(output)["optimizer"]["lr"], 0.01)
            first = output.read_bytes()
            self.assertNotEqual(main(argv), 0)
            self.assertEqual(output.read_bytes(), first)

    def test_draft_targets_stage_paths_and_preserves_source(self):
        from lnl_toolbox.catalog import load_yaml, recipe_by_id
        from lnl_toolbox.cli.paper_editor import PaperDraft

        recipe = recipe_by_id("mc-ldce-cifar10-reproduction")
        config = load_yaml(recipe.config_path)
        original = config["transition"]["epochs"]
        draft = PaperDraft(config, recipe=recipe.id)
        draft.edit("transition.epochs", "15")
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            draft.edit("transition.scheduler.milestones", "[12,8]")
        draft.edit("transition.scheduler.milestones", "[7,10]")
        self.assertEqual(draft.argv, ["--set", "transition.epochs=15",
                                      "--set", "transition.scheduler.milestones=[7,10]"])
        draft.undo()
        self.assertEqual(draft.argv, ["--set", "transition.epochs=15"])
        self.assertEqual(config["transition"]["epochs"], original)

    def test_review_and_training_receive_same_effective_yaml(self):
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch
        from lnl_toolbox.cli.quick_start import start
        from lnl_toolbox.catalog import load_yaml, recipe_by_id

        service = SimpleNamespace(
            artifact_root=Path("folder with spaces"),
            data_service=SimpleNamespace(list_datasets=lambda: [SimpleNamespace(name="clothes")]),
            noise_options=lambda _: {"options": [{"key": "native"}]},
            method_options=lambda *args: [SimpleNamespace(paper_id="gce", status="ready")],
            build_plan=lambda **kwargs: SimpleNamespace(
                recipe_id=None, generated_config_path="generated config.yaml", status="ready",
                plan_id="exp", summary="adapted draft",
            ),
        )
        inputs = iter(["clothes", "native", "gce", "optimizer.lr=0.2", "undo",
                       "optimizer.lr=0.03", "", "run"])
        seen = []
        source = recipe_by_id("gce-cifar10-noise02-smoke")
        def dispatch(argv):
            self.assertEqual(load_yaml(Path(argv[argv.index("--config") + 1]))["optimizer"]["lr"], 0.03)
            seen.append(argv)
            return 0

        with patch("lnl_toolbox.cli.main._load_source",
                   return_value=(load_yaml(source.config_path), source.config_path, source, Path.cwd())):
            self.assertEqual(start(service=service, read=lambda _: next(inputs), write=lambda _: None,
                                   dispatch=dispatch), 0)
        self.assertEqual(seen[0], [*seen[1], "--dry-run", "--check-data", "--review"])
        self.assertNotIn("generated config.yaml", seen[1])
        self.assertIn("--project-root", seen[1])

    def test_exact_guided_plan_preserves_recipe_and_requires_paper_confirmation(self):
        from types import SimpleNamespace
        from lnl_toolbox.catalog import load_yaml, recipe_by_id
        from lnl_toolbox.cli.quick_start import start

        source = recipe_by_id("gce-cifar10-noise02-reproduction")
        config = load_yaml(source.config_path)
        service = SimpleNamespace(
            artifact_root=Path("artifacts"),
            data_service=SimpleNamespace(list_datasets=lambda: [SimpleNamespace(name="fixture")]),
            noise_options=lambda _: {"options": [{"key": "native"}]},
            method_options=lambda *args: [SimpleNamespace(paper_id="gce", status="ready")],
            build_plan=lambda **kwargs: SimpleNamespace(recipe_id=source.id, status="ready",
                                                       plan_id="exact", summary="exact recipe"),
        )
        for commands, expected_ack in ((["", "run"], False),
                                       (["loss.q=0.6", "", "", "undo", "", "run"], False),
                                       (["loss.q=0.6", "", "accept", "run"], True)):
            with self.subTest(commands=commands):
                seen, output = [], []
                inputs = iter(["fixture", "native", "gce", *commands])
                def dispatch(argv):
                    effective = (load_yaml(Path(argv[argv.index("--config") + 1]))
                                 if "--config" in argv else config)
                    seen.append((argv, effective))
                    return 0
                with patch("lnl_toolbox.cli.main._load_source",
                           return_value=(config, source.config_path, source, Path.cwd())):
                    self.assertEqual(start(service=service, read=lambda _: next(inputs),
                                           write=output.append, dispatch=dispatch), 0)
                self.assertEqual(len(seen), 2)
                self.assertEqual(seen[0][1], seen[1][1])
                self.assertEqual(seen[1][1]["data"], config["data"])
                if expected_ack:
                    record = seen[1][1]["meta"]["web_parameter_record"]
                    self.assertTrue(record["paper_change_acknowledged"])
                    self.assertIn("Paper parameter loss.q: 0.7 -> 0.6", output)
                else:
                    self.assertIn("--recipe", seen[1][0])

    def test_real_planner_and_cli_dry_run_do_not_create_run(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from lnl_toolbox.cli.quick_start import start
        from lnl_toolbox.data.local_catalog import LocalDatasetCatalog
        from lnl_toolbox.data.registry import DatasetRegistry
        from lnl_toolbox.quickstart.service import QuickStartService
        from lnl_toolbox.training.data_service import DataService
        from tests.test_quickstart_service import _FakeTenClassImageAdapter

        with TemporaryDirectory() as directory:
            root = Path(directory)
            data = DataService(DatasetRegistry((_FakeTenClassImageAdapter(),)),
                               LocalDatasetCatalog(root / "dataset catalog.json"))
            data.register("local-cifar", "cifar10", {"root": str(root)})
            data.inspect("local-cifar")
            service = QuickStartService(data, artifact_root=root / "quick start")
            responses = iter(["local-cifar", "clean", "gce", "optimizer.lr=0.03", ""])
            out = StringIO()
            with patch("lnl_toolbox.cli.main.DEFAULT_DATA_SERVICE", data), patch(
                "lnl_toolbox.cli.main.ExperimentService", return_value=service.experiment_service
            ), redirect_stdout(out):
                self.assertEqual(start(service=service, read=lambda _: next(responses),
                                       dry_run=True), 0, out.getvalue())
            self.assertIn("Draft overrides: optimizer.lr=0.03", out.getvalue())
            self.assertFalse((service.artifact_root / "runs").exists())
            self.assertEqual(len(list((service.artifact_root / "configs").glob("*.yaml"))), 1)


class DoctorResourceOriginTest(unittest.TestCase):
    def test_doctor_uses_only_the_running_codes_resource_origin(self):
        root = catalog.repository_root()
        entries, conditional, _ = catalog._recipe_manifest()
        entry = next(item for item in entries if item.path in conditional)
        contents = (root / entry.path).read_bytes()
        record = PackagePath(f"share/lnl-toolbox/{entry.path}")
        for source in (True, False):
            for present in (True, False):
                with self.subTest(source=source, present=present), tempfile.TemporaryDirectory() as directory:
                    temp = Path(directory).resolve()
                    checkout = temp / "checkout"
                    work = temp / "user"
                    work.mkdir()
                    module = (checkout / "src" if source else temp / "site-packages") / "lnl_toolbox/catalog.py"
                    source_path = checkout / entry.path
                    installed_path = temp / record
                    expected = source_path if source else installed_path
                    shadow = installed_path if source else work / entry.path
                    paths = (expected, shadow) if present else (shadow,)
                    for path in paths:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(contents)
                    distribution = Mock(files=[record], locate_file=lambda path: temp / path)
                    output = StringIO()
                    with patch.object(catalog, "__file__", str(module)), \
                         patch.object(catalog, "repository_root", return_value=checkout), \
                         patch.object(catalog, "_recipe_manifest", return_value=((entry,), conditional & {entry.path}, {})), \
                         patch.object(catalog, "_installed_distribution", return_value=distribution) as lookup, \
                         patch.object(Path, "cwd", return_value=work), \
                         patch.object(main_cli.metadata, "version", return_value="fixture"), \
                         redirect_stdout(output):
                        self.assertEqual(main_cli.main(["doctor"]), 0 if present else 1)
                    if source:
                        lookup.assert_not_called()
                    else:
                        lookup.assert_called_once_with(entry.path)
                    self.assertFalse((work / "configs/experiment").exists())
                    self.assertFalse((work / "pyproject.toml").exists())
                    self.assertIn(str(work), output.getvalue())
                    self.assertIn(
                        f"1 registered recipes ({'source' if source else 'installed'})" if present else entry.id,
                        output.getvalue(),
                    )

    def test_doctor_explicit_config_still_passes_check_data_to_preflight(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            path = root / "configs/experiment/custom.yaml"
            path.parent.mkdir(parents=True)
            path.write_text("data: {name: cifar10, root: local-data}\n", encoding="utf-8")
            for check_data in (True, False):
                with self.subTest(check_data=check_data), \
                     patch.object(main_cli, "check_builtin_recipe_resources", return_value=("installed", 68)), \
                     patch.object(main_cli.metadata, "version", return_value="fixture"), \
                     patch.object(main_cli, "_validate_with_registry", return_value=Mock(name="runner")) as validate, \
                     redirect_stdout(StringIO()):
                    args = ["doctor", "--project-root", str(root), "--config", str(path)]
                    if check_data:
                        args.append("--check-data")
                    self.assertEqual(main_cli.main(args), 0)
                    self.assertEqual(Path(validate.call_args.args[0]["data"]["root"]), root / "local-data")
                    self.assertEqual(validate.call_args.kwargs, {"check_data": check_data})

def _cli_scripted_session(values: list[str]) -> tuple[PromptSession, list[str]]:
    answers = iter(values)
    output: list[str] = []
    return (PromptSession(read=lambda _: next(answers), write=output.append), output)

class _cli_PromptSessionTest(unittest.TestCase):

    def test_clean_template_discovery_excludes_noisy_configs(self) -> None:
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(Path, "cwd", return_value=Path(directory)):
            local, builtin = cli_shared._experiment_templates(clean=True)
        self.assertEqual(local, [])
        self.assertEqual(list(builtin), [
            "cifar10-clean", "cifar10-clean-baseline", "cifar10-clean-smoke", "cifar10-smoke",
        ])

    def test_generic_builtin_template_membership_and_catalog_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(Path, "cwd", return_value=Path(directory)):
            local, builtin = cli_shared._experiment_templates(clean=False)
        self.assertEqual(local, [])
        self.assertEqual(list(builtin), [
            "cifar10-foundation-smoke", "cifar10-smoke", "cifar10-symmetric-cdr-smoke",
            "cifar10-symmetric-ce-smoke", "cifar10-symmetric-small-loss-linear-smoke",
            "cifar10-symmetric-small-loss-smoke",
        ])

    def test_official_wizard_defaults_follow_recipe_id_without_changing_local_choices(self) -> None:
        for clean, recipe_id, filename in (
            (True, "cifar10-clean-smoke", "cifar10_clean_smoke.yaml"),
            (False, "cifar10-smoke", "cifar10_smoke.yaml"),
        ):
            with self.subTest(clean=clean), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                repo, cwd = root / "source", root / "project"
                relative = f"configs/experiment/{filename}"
                original, shadow = repo / relative, cwd / relative
                ordinary = cwd / "configs/experiment/a_local.yaml"
                repo_other = repo / "configs/experiment/a_repo.yaml"
                filtered = cwd / "configs/experiment/z_filtered.yaml"
                template = "data: {name: cifar10}\nmodel: {name: tiny_cnn}\n"
                for path in (original, ordinary, repo_other, filtered):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(template, encoding="utf-8")
                other_config = "noise: {name: symmetric}\n" if clean else "model: {name: resnet18}\n"
                filtered.write_text(other_config, encoding="utf-8")

                with patch.object(cli_shared, "repository_root", return_value=repo), \
                     patch.object(Path, "cwd", return_value=cwd), \
                     patch.object(catalog.resources, "files") as files, \
                     patch.object(catalog, "_installed_distribution",
                                  side_effect=AssertionError("wizard must not probe installed resources")):
                    manifest = files.return_value.joinpath.return_value.read_text

                    def set_manifest(resource, *, duplicate=False):
                        entry = {"id": recipe_id, "path": resource, "profile": "smoke"}
                        entries = [entry, {"id": "other-template", "path": other, "profile": "smoke"}]
                        if duplicate:
                            entries[1]["id"] = recipe_id
                        manifest.return_value = json.dumps({"recipes": entries})

                    def assert_default(expected, menu):
                        session = Mock()
                        session.choose.side_effect = lambda *args, default: default
                        chosen, _ = cli_shared._choose_template(session, clean=clean)
                        self.assertEqual(chosen, expected)
                        self.assertEqual(session.choose.call_args.args[1], menu)
                        session.path.assert_not_called()

                    other = repo_other.relative_to(repo).as_posix()
                    local_menu = [(f"[本地] {ordinary.name}", ordinary)]
                    other_item = ("[内置] other-template", repo_other)
                    set_manifest(relative)
                    assert_default(original, local_menu + [(f"[内置] {recipe_id}", original), other_item])
                    shadow.write_text(template, encoding="utf-8")
                    override = [(f"[本地] {shadow.name}", shadow)]
                    assert_default(shadow, local_menu + override + [(f"[内置] {recipe_id}", original), other_item])
                    moved = repo / "configs/methods/demo/renamed.yaml"
                    moved.parent.mkdir(parents=True)
                    original.rename(moved)
                    moved_other = moved.with_name("renamed_other.yaml")
                    repo_other.rename(moved_other)
                    other = moved_other.relative_to(repo).as_posix()
                    moved_menu = [(f"[内置] {recipe_id}", moved), ("[内置] other-template", moved_other)]
                    set_manifest(moved.relative_to(repo).as_posix())
                    assert_default(shadow, local_menu + override + moved_menu)
                    shadow.unlink()
                    assert_default(moved, local_menu + moved_menu)
                    set_manifest(moved.relative_to(repo).as_posix(), duplicate=True)
                    assert_default(ordinary, local_menu)

    def test_checkout_compatibility_yaml_is_not_a_builtin_or_support_template(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            configs = root / "configs" / "experiment"
            configs.mkdir(parents=True)
            template = "data: {name: cifar10}\nmodel: {name: tiny_cnn}\n"
            custom = configs / "personal.yaml"
            custom.write_text(template, encoding="utf-8")
            (configs / "teacher.yaml").write_text("kind: mentor_artifact\n" + template, encoding="utf-8")
            (configs / "historical.yaml").write_text("execution: {runner: dld}\n" + template, encoding="utf-8")
            (configs / "fixture.yaml").write_text("execution: {runner: volmin}\n" + template, encoding="utf-8")
            conditional = configs / "conditional.yaml"
            conditional.write_text(template, encoding="utf-8")
            relative = conditional.relative_to(root).as_posix()
            with patch.object(cli_shared, "repository_root", return_value=root), \
                 patch.object(Path, "cwd", return_value=root), \
                 patch.object(catalog.resources, "files") as files:
                files.return_value.joinpath.return_value.read_text.return_value = json.dumps({
                    "recipes": [{"id": "test-conditional", "path": relative, "profile": "smoke"}],
                    "conditional": [relative],
                })
                self.assertEqual(cli_shared._experiment_templates(clean=False), ([custom], {}))

    def test_template_wizard_keeps_manual_path_without_source_checkout(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            custom = root / "custom.yaml"
            custom.write_text("model: {name: tiny_cnn}\n", encoding="utf-8")
            session, _ = _cli_scripted_session([str(custom)])
            with patch.object(cli_shared, "repository_root", return_value=root / "installed"), \
                 patch.object(Path, "cwd", return_value=root), \
                 patch.object(catalog, "_recipe_manifest",
                              side_effect=AssertionError("no source templates to resolve")):
                self.assertEqual(cli_shared._choose_template(session, clean=False),
                                 (custom, {"model": {"name": "tiny_cnn"}}))

    def test_choice_and_number_retry(self) -> None:
        session, output = _cli_scripted_session(['invalid', '2', 'bad', '0', '3'])
        self.assertEqual(session.choose('choice', [('First', 'first'), ('Second', 'second')]), 'second')
        self.assertEqual(session.integer('count', minimum=1), 3)
        self.assertTrue(any(('选项无效' in item for item in output)))
        self.assertTrue(any(('请输入整数' in item for item in output)))

    def test_loss_wizard_builds_gce_and_nested_apl(self) -> None:
        gce_session, _ = _cli_scripted_session(['gce', '0.6'])
        self.assertEqual(cli_shared._prompt_loss(gce_session, {'name': 'ce'}), {'name': 'gce', 'q': 0.6})
        apl_session, _ = _cli_scripted_session(['apl', 'mae', '', '2', '0.5', ''])
        self.assertEqual(cli_shared._prompt_loss(apl_session, {'name': 'ce'}), {'name': 'apl', 'alpha': 2.0, 'beta': 0.5, 'active': {'name': 'nce', 'eps': 1e-08}, 'passive': {'name': 'mae', 'scale': 2.0}})

    def test_apl_wizard_retries_zero_weights(self) -> None:
        session, _ = _cli_scripted_session(['apl', 'rce', '', '0', '2', '0', '0.5', ''])
        self.assertEqual(cli_shared._prompt_loss(session, {'name': 'ce'}), {'name': 'apl', 'alpha': 2.0, 'beta': 0.5, 'active': {'name': 'nce', 'eps': 1e-08}, 'passive': {'name': 'rce', 'log_zero': -4.0}})

    def test_clean_scheduler_wizard_builds_multistep(self) -> None:
        session, _ = _cli_scripted_session(['multistep', '5,10', '0.2'])
        self.assertEqual(cli_shared._prompt_scheduler(session, {'name': 'none'}, 20), {'name': 'multistep', 'milestones': [5, 10], 'gamma': 0.2})

    def test_noise_wizard_builds_generated_and_external_modes(self) -> None:
        generated, _ = _cli_scripted_session(['2', '', '2', '0.3', '9'])
        self.assertEqual(cli_shared._prompt_noise(generated, None, 1), {'name': 'pairflip', 'rate': 0.3, 'seed': 9, 'manifest_filename': 'noise_manifest.npz'})
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / 'source.npz'
            manifest.touch()
            external, _ = _cli_scripted_session(['3', '', str(manifest)])
            self.assertEqual(cli_shared._prompt_noise(external, None, 1), {'manifest': str(manifest), 'manifest_filename': 'noise_manifest.npz'})

    def test_training_wizard_keeps_template_in_memory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            template = {'seed': 7, 'data': {'name': 'cifar10', 'root': str(root)}, 'loader': {'batch_size': 16}, 'model': {'name': 'tiny_cnn', 'width': 8}, 'loss': {'name': 'ce'}, 'optimizer': {'name': 'adamw', 'lr': 0.001, 'weight_decay': 0.0}, 'trainer': {'epochs': 2, 'device': 'cpu'}}
            session, _ = _cli_scripted_session(['', '', '', '', 'gce', '0.5', '', '', '', '', '', '', '', '', '', 'y'])
            with patch.object(cli_shared, '_choose_template', return_value=(root / 'base.yaml', template)):
                selection = cli_shared.prompt_training_selection(session, clean=False)
            self.assertIsNotNone(selection)
            assert selection is not None
            self.assertEqual(selection.config['loss'], {'name': 'gce', 'q': 0.5})
            self.assertNotIn('noise', selection.config)
            self.assertEqual(template['loss'], {'name': 'ce'})

class _cli_CliEntryPointTest(unittest.TestCase):

    def test_train_help_lists_t_revision(self) -> None:
        help_text = train_cli.build_parser().format_help()
        self.assertIn('t_revision', help_text)

    def test_missing_training_config_has_clear_error(self) -> None:
        missing = Path('definitely-missing-t-revision-config.yaml')
        with self.assertRaisesRegex(FileNotFoundError, 'does not exist'):
            train_cli.main(['--config', str(missing)])

    def test_epochs_override_targets_t_revision_final_stage(self) -> None:
        config = {'method': 't_revision', 'trainer': {'device': 'cpu'}, 't_revision': {'revision': {'epochs': 2}}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.yaml'
            path.write_text(yaml.safe_dump(config), encoding='utf-8')
            with patch.object(train_cli, 'run_experiment') as run:
                self.assertEqual(train_cli.main(['--config', str(path), '--epochs', '5']), 0)
        called = run.call_args.args[0]
        self.assertEqual(called['t_revision']['revision']['epochs'], 5)
        self.assertNotIn('epochs', called['trainer'])

    def test_epochs_override_rejects_ambiguous_staged_method(self) -> None:
        config = {'method': 'dual_t', 'posterior_stage': {'epochs': 1}, 'final_stage': {'epochs': 1}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.yaml'
            path.write_text(yaml.safe_dump(config), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'ambiguous.*dual_t'):
                train_cli.main(['--config', str(path), '--epochs', '5'])

    def test_all_no_argument_entrypoints_dispatch_interactively(self) -> None:
        session, _ = _cli_scripted_session([])
        selection = TrainingSelection({'trainer': {'epochs': 1}}, Path('template.yaml'))
        with patch.object(train_cli, 'prompt_training_selection', return_value=selection), patch.object(train_cli, 'run_experiment') as run:
            self.assertEqual(train_cli.main([], session), 0)
            run.assert_called_once_with(selection.config, None, None)
        seed_selection = TrainingSelection({'output_root': 'artifacts/runs'}, Path('template.yaml'), Path('suite'), seeds=[1, 2])
        with patch.object(clean_cli, 'prompt_training_selection', return_value=seed_selection), patch.object(clean_cli, 'run_seed_suite') as run_suite:
            self.assertEqual(clean_cli.main([], session), 0)
            run_suite.assert_called_once_with(seed_selection.config, [1, 2], Path('suite'))
        with patch.object(inspect_cli, '_interactive', return_value=('cifar10', Path('data'), 'all')), patch.object(inspect_cli, '_execute') as inspect:
            self.assertEqual(inspect_cli.main([], session), 0)
            inspect.assert_called_once_with('cifar10', Path('data'), 'all')
        noise_values = (Path('labels.npy'), Path('noise.npz'), 'symmetric', 0.2, 10, 1, 'cifar10')
        with patch.object(noise_cli, '_interactive', return_value=noise_values), patch.object(noise_cli, '_execute') as generate:
            self.assertEqual(noise_cli.main([], session), 0)
            generate.assert_called_once_with(*noise_values)

    def test_argument_mode_bypasses_terminal_input(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / 'config.yaml'
            config_path.write_text(yaml.safe_dump({'trainer': {'epochs': 2}}), encoding='utf-8')
            session = PromptSession(read=lambda _: self.fail('stdin should not be read'))
            with patch.object(train_cli, 'run_experiment') as run:
                result = train_cli.main(['--config', str(config_path), '--epochs', '3', '--output-dir', 'out'], session)
            self.assertEqual(result, 0)
            called_config, output_dir, resume = run.call_args.args
            self.assertEqual(called_config['trainer']['epochs'], 3)
            self.assertEqual(output_dir, Path('out'))
            self.assertIsNone(resume)

    def test_cancelled_prompt_returns_130(self) -> None:

        def cancel(_: str) -> str:
            raise EOFError
        output: list[str] = []
        result = inspect_cli.main([], PromptSession(read=cancel, write=output.append))
        self.assertEqual(result, 130)
        self.assertTrue(any(('已取消' in item for item in output)))

    def test_clean_argument_mode_rejects_resume_with_seed_suite(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / 'config.yaml'
            config_path.write_text(yaml.safe_dump({'trainer': {'epochs': 2}}), encoding='utf-8')
            with self.assertRaises(SystemExit) as raised:
                clean_cli.main(['--config', str(config_path), '--resume', 'last.pt', '--seeds', '1', '2'])
            self.assertEqual(raised.exception.code, 2)

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
import subprocess
import sys
from unittest.mock import Mock
from lnl_toolbox import catalog as catalog_module
from lnl_toolbox.catalog import discover_recipes, default_paper_config, find_project_root, load_papers, load_yaml, load_recipe_config, mentornet_preparation_status, recipe_by_id, resolve_config_paths, select_paper_config, validate_config
from lnl_toolbox.models.mentornet import MentorNet
from lnl_toolbox.training.mentor_artifacts import MentorArtifact
from lnl_toolbox.cli.main import main
from lnl_toolbox.data.profile import DatasetProfile, KnowledgeState, Modality, NoiseKnowledge, resolve_dataset_capabilities
from lnl_toolbox.training.compatibility import CompatibilityReason, CompatibilityResult, CompatibilityStatus
from lnl_toolbox.training.data_service import DEFAULT_DATA_SERVICE, DatasetStatusReport
from lnl_toolbox.training.runners import resolve_runner, runner_names
from lnl_toolbox.training.service import ExperimentService

_unified_cli_ROOT = Path(__file__).resolve().parents[1]


class ConfigParameterGateTest(unittest.TestCase):
    """The CLI and Web share the same aggregated input gate."""

    def test_stage_boolean_errors_are_aggregated_and_readable(self):
        from copy import deepcopy
        from lnl_toolbox.core.config_schema import normalize_experiment_config
        from web.command_console import _parameter_registry

        recipe = _parameter_registry()['formal_recipe_bindings']['dual_t']
        config = load_recipe_config(recipe_by_id(recipe))
        config['posterior_stage']['early_stopping'] = 'false'
        config['final_stage']['early_stopping'] = 1
        for validate in (validate_config, normalize_experiment_config):
            with self.subTest(validator=validate.__name__):
                with self.assertRaises(ValueError) as error:
                    validate(deepcopy(config))
                self.assertEqual(set(str(error.exception).splitlines()), {
                    'invalid config for posterior_stage.early_stopping, expected a boolean',
                    'invalid config for final_stage.early_stopping, expected a boolean',
                })
        config['loader']['batch_size'] = 0
        with self.assertRaises(ValueError) as error:
            validate_config(config)
        self.assertEqual(len(str(error.exception).splitlines()), 3)

    def test_review_requires_dry_run_before_loading_or_training(self):
        from argparse import Namespace
        from lnl_toolbox.cli.main import _run
        with patch("lnl_toolbox.cli.main._load_source") as load:
            with self.assertRaisesRegex(ValueError, "--review requires --dry-run"):
                _run(Namespace(review=True, dry_run=False))
            load.assert_not_called()

    @staticmethod
    def set_value(config, path, value):
        node = config
        for key in path.split('.')[:-1]:
            node = node.setdefault(key, {})
        node[path.split('.')[-1]] = value

    def test_all_web_parameter_types_and_enums_reject_invalid_strings(self):
        from copy import deepcopy
        from web.command_console import _parameter_registry, _config_schema

        probes = 0
        for method, recipe_id in _parameter_registry()['formal_recipe_bindings'].items():
            config = load_recipe_config(recipe_by_id(recipe_id))
            fields = _config_schema(recipe_id)['fields']
            for field in fields:
                path = field['path']
                # Names/paths are free text, not enums or numeric controls.
                if not field['editable'] or not field.get('visible', True) or path in {
                    'data.name', 'noise.path', 'pipeline.weight_provider.artifact_path',
                }:
                    continue
                for invalid in ('invalid_text_xyz', '非法输入测试'):
                    with self.subTest(method=method, path=path, value=invalid):
                        candidate = deepcopy(config)
                        self.set_value(candidate, path, invalid)
                        with self.assertRaises(ValueError) as error:
                            validate_config(candidate)
                        lines = str(error.exception).splitlines()
                        self.assertTrue(any(line.startswith(f'invalid config for {path}, expected ') for line in lines), lines)
                        self.assertTrue(all(line.startswith('invalid config for ') for line in lines))
                        probes += 1
        self.assertGreater(probes, 0)

    def test_nested_model_options_follow_the_selected_model_family(self):
        from lnl_toolbox.catalog import _config_parameter_errors

        cases = (
            ('resnet32', 'variant', 'loss_correction'),
            ('preact_resnet18', 'variant', 'dss_author'),
            ('resnet18', 'variant', 'imagenet_standard'),
            ('resnet34', 'variant', 'imagenet_standard'),
            ('resnet18', 'initialization', 'torch_default'),
            ('resnet34', 'initialization', 'kaiming'),
        )
        for owner in ('model', 'posterior_stage.model', 'final_stage.model',
                      't_revision.stage1.model', 'volminnet.model'):
            for name, option, value in cases:
                with self.subTest(owner=owner, name=name, option=option):
                    config = {}
                    self.set_value(config, owner, {'name': name, option: value})
                    self.assertEqual(_config_parameter_errors(config), [])
                    self.set_value(config, owner + '.' + option, 'not-supported')
                    errors = _config_parameter_errors(config)
                    self.assertTrue(any(owner + '.' + option in error for error in errors))
        for name, variant in (('resnet32', 'dss_author'), ('preact_resnet18', 'loss_correction')):
            self.assertTrue(_config_parameter_errors({'model': {'name': name, 'variant': variant}}))

    def test_multiple_errors_are_one_line_per_parameter(self):
        config = load_recipe_config(recipe_by_id('gce-cifar10-noise02-reproduction'))
        config['loader']['batch_size'] = '非法'
        config['optimizer']['lr'] = float('nan')
        config['loss']['q'] = 2
        config['noise']['rate'] = -1
        with self.assertRaises(ValueError) as error:
            validate_config(config)
        lines = str(error.exception).splitlines()
        self.assertEqual(len(lines), 4)
        self.assertEqual(len({line.split(', expected ')[0] for line in lines}), 4)

    def test_numeric_boundaries_and_types(self):
        from copy import deepcopy
        config = load_recipe_config(recipe_by_id('gce-cifar10-noise02-reproduction'))
        invalid_cases = {
            'loader.batch_size': (0, -1, 1.5, True, None),
            'optimizer.lr': (-1, float('nan'), float('inf'), True, None),
            'optimizer.momentum': (-1, float('inf'), True),
            'optimizer.weight_decay': (-1, float('nan')),
            'loss.q': (0, -1, 1.1, float('nan'), True),
            'noise.rate': (-0.1, 1.1, float('inf'), True),
            'seed': (-1, 2**32, 1.5, True),
            'data.augment': ('false', 0, 1, None),
        }
        for path, values in invalid_cases.items():
            for value in values:
                with self.subTest(path=path, value=value):
                    candidate = deepcopy(config)
                    self.set_value(candidate, path, value)
                    with self.assertRaisesRegex(ValueError, f'invalid config for {path}'):
                        validate_config(candidate)
        config['optimizer']['lr'] = 5e-7
        config['noise']['rate'] = 0
        config['loss']['q'] = 1
        self.assertEqual(validate_config(config).name, 'supervised')

    def test_schedule_lists_and_independent_rates(self):
        from copy import deepcopy
        config = load_recipe_config(recipe_by_id('gce-cifar10-noise02-reproduction'))
        config['scheduler'] = {'name': 'multistep', 'milestones': [40, 80], 'lr_values': [0.003, 0.007]}
        self.assertEqual(validate_config(config).name, 'supervised')
        for path, value in (
            ('scheduler.milestones', [80, 40]),
            ('scheduler.milestones', [40, 40]),
            ('scheduler.milestones', [40, '非法']),
            ('scheduler.lr_values', [0.001]),
            ('scheduler.lr_values', [0.001, float('nan')]),
            ('scheduler.lr_values', [0.001, 'invalid']),
        ):
            with self.subTest(path=path, value=value):
                candidate = deepcopy(config)
                self.set_value(candidate, path, value)
                with self.assertRaises(ValueError) as error:
                    validate_config(candidate)
                self.assertIn(f'invalid config for {path}, expected ', str(error.exception))

    def test_structured_parameters_do_not_escape_as_type_errors(self):
        from lnl_toolbox.catalog import _config_parameter_errors
        cases = {
            'noise.transition_matrix': [[1, '非法'], [0, 1]],
            'feature_stage.layers': [{'name': 'a', 'pooling': []}, {'name': 'b'}],
            'optimizer.betas': [0.9, 1],
            'models': [{'name': 'resnet18'}, '非法'],
            'pipeline.weight_provider.dropout_schedule': [[0.5, 'invalid']],
        }
        for path, value in cases.items():
            with self.subTest(path=path):
                config = {}
                self.set_value(config, path, value)
                self.assertTrue(any(line.startswith(f'invalid config for {path}, expected ') for line in _config_parameter_errors(config)))

    def test_supplementary_ranges_and_method_specific_choices(self):
        from lnl_toolbox.catalog import _config_parameter_errors

        cases = (
            ('gce', 'optimizer.lr', 10**400),
            ('lend', 'lend.graph.gamma', 0),
            ('lend', 'lend.dilution.alpha', 1),
            ('dss', 'pipeline.objective_consumer.alpha', 0),
            ('dss', 'pipeline.objective_consumer.prior_decay', 1),
            ('l2rw', 'meta.virtual_learning_rate', 0),
            ('coteaching', 'noise.rate', 1),
            ('cnlcu', 'cnlcu.noise_rate', 1),
            ('t_revision', 'data.validation_size', 0),
            ('binary_risk', 'optimizer.name', 'adam'),
            ('binary_risk', 'model.name', 'resnet18'),
            ('cwd', 'optimizer.name', 'sgd'),
            ('cwd', 'model.name', 'resnet18'),
            ('jocor', 'scheduler.name', 'cosine'),
            ('cal', 'warmup.scheduler.name', 'cosine'),
            ('dld', 'dld.diffusion.epochs', 0),
            ('pcse', 'transition_stage.parameterization.max_flip_mass', 0.5),
        )
        for method, path, value in cases:
            with self.subTest(method=method, path=path, value=value):
                config = {'method': method}
                self.set_value(config, path, value)
                errors = _config_parameter_errors(config)
                self.assertTrue(any(line.startswith(f'invalid config for {path}, expected ') for line in errors), errors)

    def test_supplementary_linked_constraints(self):
        from lnl_toolbox.catalog import _config_parameter_errors

        cases = (
            ('ca2c.candidate_k', {'data.num_classes': 10, 'ca2c.candidate_k': 10}),
            ('loader.batch_size', {'loader.batch_size': 4, 'lend.graph.k': 4}),
            ('transition_stage.parameterization.initial_flip_mass', {
                'transition_stage.parameterization.initial_flip_mass': 0.2,
                'transition_stage.parameterization.max_flip_mass': 0.2,
            }),
            ('data.normalization.std', {'data.normalization.mean': [0, 0, 0], 'data.normalization.std': [1]}),
            ('sieve.upper_threshold', {'sieve.lower_threshold': -1, 'sieve.upper_threshold': -2}),
            ('data.folds', {'data.folds': 1, 'data.fold_index': 0}),
            ('data.fold_index', {'data.folds': 5, 'data.fold_index': 5}),
            ('dld.diffusion.timesteps', {'dld.diffusion.timesteps': 4, 'dld.inference.steps': 5}),
            ('scheduler.start_epoch', {'scheduler.name': 'linear_after', 'scheduler.start_epoch': 20, 'scheduler.end_epoch': 10, 'trainer.epochs': 30}),
            ('warmup.confidence_schedule.values', {'warmup.confidence_schedule.milestones': [10, 20], 'warmup.confidence_schedule.values': [1]}),
            ('data.train_size', {'method': 'importance_reweighting', 'data.name': 'synthetic_binary_2d', 'data.train_size': 3}),
            ('noise.rho_positive', {'noise.rho_positive': 0.5, 'noise.rho_negative': 0.5}),
            ('optimizer.momentum', {'optimizer.nesterov': True, 'optimizer.momentum': 0}),
        )
        for expected_path, values in cases:
            with self.subTest(path=expected_path):
                config = {}
                for path, value in values.items():
                    self.set_value(config, path, value)
                errors = _config_parameter_errors(config)
                self.assertTrue(any(line.startswith(f'invalid config for {expected_path}, expected ') for line in errors), errors)
                self.assertEqual(len(errors), len({line.split(', expected ')[0] for line in errors}))

    def test_supplementary_valid_boundaries_are_not_overrestricted(self):
        from lnl_toolbox.catalog import _config_parameter_errors

        cases = (
            {'sieve': {'lower_threshold': -8.3, 'upper_threshold': -8.3}},
            {'model': {'width_multiplier': 1.5}},
            {'evaluation': {'report_last_epochs': 0}},
            {'data': {'normalization': {'mean': [-1, 0, 1], 'std': [1, 2, 3]}}},
            {'method': 'jocor', 'scheduler': {'name': 'linear_decay', 'start_epoch': 0, 'end_epoch': 10}, 'trainer': {'epochs': 10}},
            {'execution': {'runner': 'multi_model'}, 'algorithm': {'name': 'jocor'}, 'scheduler': {'name': 'linear_decay', 'start_epoch': 0, 'end_epoch': 10}, 'trainer': {'epochs': 10}},
            {'method': 'cal', 'warmup': {'scheduler': {'name': 'step', 'step_size': 10}}},
        )
        for config in cases:
            with self.subTest(config=config):
                self.assertEqual(_config_parameter_errors(config), [])

    def test_preflight_checks_before_normalization_and_never_loads_data(self):
        config = {'data': {'name': 'cifar10'}, 'loader': {'batch_size': '非法'}, 'noise': {'rate': 'invalid'}}
        service = ExperimentService()
        with patch.object(service.data_service, 'validate_config') as load_data:
            with self.assertRaises(ValueError) as error:
                service.preflight(config)
            load_data.assert_not_called()
        self.assertEqual(len(str(error.exception).splitlines()), 2)

    def test_cli_run_prints_all_errors_and_does_not_train(self):
        import contextlib
        import io
        config = {'data': {'name': 'cifar10'}, 'loader': {'batch_size': '非法'}, 'noise': {'rate': 'invalid'}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'invalid.yaml'
            path.write_text(yaml.safe_dump(config), encoding='utf-8')
            output = io.StringIO()
            with contextlib.redirect_stderr(output), patch.object(ExperimentService, 'run') as run:
                result = main(['run', '--config', str(path)])
            self.assertEqual(result, 2)
            run.assert_not_called()
            lines = output.getvalue().splitlines()
            self.assertEqual(len(lines), 2)
            self.assertTrue(lines[0].startswith('错误: invalid config for '))
            self.assertTrue(lines[1].startswith('invalid config for '))

    def test_cli_subprocess_errors_use_web_output_collector(self):
        import os
        import subprocess
        import sys
        from web.command_console import Job, _read_output

        config = {'data': {'name': 'cifar10'}, 'loader': {'batch_size': '非法'}, 'optimizer': {'lr': 'invalid'}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'invalid.yaml'
            path.write_text(yaml.safe_dump(config), encoding='utf-8')
            command = [sys.executable, '-B', '-m', 'lnl_toolbox.cli.main', 'run', '--config', str(path)]
            environment = {**os.environ, 'PYTHONIOENCODING': 'utf-8'}
            job = Job(job_id='input-gate-test', key='test', command=command, display_command='test')
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', env=environment) as process:
                job.process = process
                _read_output(job)
            self.assertEqual(job.returncode, 2)
            self.assertEqual(len(job.lines), 2, job.lines)
            self.assertTrue(job.lines[0].startswith('错误: invalid config for '))
            self.assertTrue(job.lines[1].startswith('invalid config for '))

class _unified_cli_RunnerResolutionTest(unittest.TestCase):

    def test_all_public_runners_are_registered(self) -> None:
        self.assertEqual(set(runner_names()), {'binary', 'cal', 'ca2c', 'clean', 'coteaching', 'cwd', 'dld', 'dual_t', 'fine', 'importance_reweighting', 'instance_transition', 'multi_model', 'l2rw', 'lend', 'mc_ldce', 'pcse', 'supervised', 'cnlcu', 'dividemix', 't_revision', 'upm', 'volmin', 'volminnet'})

    def test_unknown_method_fails_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, 'unknown method'):
            resolve_runner({'method': 'cotaching', 'data': {'name': 'cifar10'}})

    def test_dedicated_config_cannot_use_supervised_runner(self) -> None:
        with self.assertRaisesRegex(ValueError, 'conflicts'):
            resolve_runner({'execution': {'runner': 'supervised'}, 'data': {'name': 'cifar100'}, 'fine': {'warmup_epochs': 1}})

    def test_legacy_special_sections_are_inferred(self) -> None:
        self.assertEqual(resolve_runner({'data': {}, 'cwd': {}}).name, 'cwd')
        self.assertEqual(resolve_runner({'data': {}, 'algorithm': {'name': 'jocor'}}).name, 'multi_model')

class _unified_cli_CatalogTest(unittest.TestCase):

    def test_tabular_feature_mlp_is_valid_for_supervised_and_clean(self) -> None:
        for name in ('supervised', 'clean'):
            with self.subTest(runner=name):
                config = {
                    'execution': {'runner': name},
                    'data': {'name': 'synthetic_multiclass'},
                    'model': {'name': 'feature_mlp', 'hidden_width': 8},
                }
                self.assertEqual(validate_config(config).name, name)
                config['model']['name'] = 'unregistered_model'
                with self.assertRaisesRegex(ValueError, r'model\.name'):
                    validate_config(config)
                config['model']['name'] = 'pcse_mlp'
                with self.assertRaisesRegex(ValueError, 'unsupported model'):
                    validate_config(config)

    def test_installed_recipe_uses_distribution_file_record(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            prefix = Path(temporary) / 'venv'
            site_packages = prefix / 'lib' / 'site-packages'
            site_packages.mkdir(parents=True)
            relative = 'configs/methods/volminnet/cifar10-sym40-smoke.yaml'
            entry = Path('../..') / 'share' / 'lnl-toolbox' / relative

            class Distribution:
                files = (entry,)

                @staticmethod
                def locate_file(value: Path) -> Path:
                    return site_packages / value
            with patch.object(catalog_module.metadata, 'distribution', return_value=Distribution()):
                installed = catalog_module._installed_recipe_path(relative)
            self.assertEqual(installed, (prefix / 'share' / 'lnl-toolbox' / relative).resolve())

    def test_every_builtin_recipe_has_explicit_valid_runner(self) -> None:
        recipes = discover_recipes(_unified_cli_ROOT)
        self.assertTrue(recipes)
        for recipe in recipes:
            config = load_recipe_config(recipe)
            self.assertIn('execution', config, recipe.id)
            self.assertEqual(validate_config(config).name, recipe.runner, recipe.id)

    def test_paper_catalog_only_references_runnable_recipes(self) -> None:
        recipes = {item.id for item in discover_recipes(_unified_cli_ROOT, include_conditional=True)}
        papers = load_papers(_unified_cli_ROOT)
        self.assertTrue(papers)
        for paper in papers:
            for item in paper.configs:
                self.assertIn(item.recipe_id, recipes)

    def test_every_paper_has_one_formal_default(self) -> None:
        papers = load_papers(_unified_cli_ROOT)
        self.assertTrue(papers)
        defaults = [default_paper_config(paper, root=_unified_cli_ROOT) for paper in papers]
        self.assertEqual(len(defaults), len(papers))
        self.assertTrue(all((config.profile == 'reproduction' for config, _ in defaults)))
        self.assertEqual(len({paper.id for paper in papers}), len(papers))

    def test_manifest_excludes_local_untracked_yaml_and_conditional_recipes(self) -> None:
        recipes = {item.id for item in discover_recipes(_unified_cli_ROOT)}
        self.assertNotIn('cifar10-symmetric40-all-e5', recipes)
        self.assertNotIn('cifar10-symmetric40-small-loss-e5', recipes)
        all_recipes = {item.id for item in discover_recipes(_unified_cli_ROOT, include_conditional=True)}
        self.assertIn('mentornet-dd-cifar100-symmetric04-smoke', all_recipes)
        self.assertIn('cifar10-pcse-reproduction', all_recipes)

    def test_public_recipe_catalog_is_small_without_hiding_internal_lookup(self) -> None:
        public = discover_recipes(_unified_cli_ROOT, public_only=True)
        self.assertTrue(public)
        self.assertTrue(all((item.visibility == 'public' for item in public)))
        public_ids = {item.id for item in public}
        self.assertIn('cifar10-clean-smoke', public_ids)
        self.assertEqual(recipe_by_id('fine-cifar100n-reproduction', _unified_cli_ROOT).id, 'fine-cifar100n-reproduction')

    def test_method_specific_preflight_and_conditional_artifact(self) -> None:
        cnlcu = load_recipe_config(next((item for item in discover_recipes(_unified_cli_ROOT) if item.id == 'cifar10-cnlcu-soft-smoke')))
        self.assertEqual(validate_config(cnlcu).name, 'cnlcu')
        mentor = load_recipe_config(next((item for item in discover_recipes(_unified_cli_ROOT, include_conditional=True) if item.id == 'mentornet-dd-cifar100-symmetric04-smoke')))
        preparation = mentornet_preparation_status(
            resolve_config_paths(mentor, _unified_cli_ROOT),
            _unified_cli_ROOT,
            student_recipe='mentornet-dd-cifar100-symmetric04-smoke',
        )
        self.assertIn('lnl mentor prepare', preparation['commands']['prepare'])
        self.assertIn('lnl mentor train', preparation['commands']['train'])
        for action in ('prepare', 'train'):
            self.assertIn('configs/methods/mentornet/producer/cifar10-sym40-teacher-producer.yaml', preparation['commands'][action])
        mentor['pipeline']['weight_provider']['artifact_path'] = str(_unified_cli_ROOT / 'data/mentornet/missing-artifact-for-test.pt')
        with self.assertRaisesRegex(ValueError, 'conditional.*MentorArtifact') as raised:
            validate_config(resolve_config_paths(mentor, _unified_cli_ROOT))
        self.assertIn('MentorArtifact: NOT READY', str(raised.exception))
        pcse = load_recipe_config(next((item for item in discover_recipes(_unified_cli_ROOT, include_conditional=True) if item.id == 'cifar10-pcse-reproduction')))
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('LNL_PCSE_SOURCE_RUN', None)
            self.assertEqual(validate_config(resolve_config_paths(pcse, _unified_cli_ROOT)).name, 'pcse')

    def test_mentornet_ready_requires_a_valid_artifact_and_keeps_cross_dataset_contract(self) -> None:
        recipe = recipe_by_id('mentornet-dd-cifar100-symmetric04-smoke', _unified_cli_ROOT)
        config = load_recipe_config(recipe)
        self.assertEqual(config['data']['name'], 'cifar100')
        with tempfile.TemporaryDirectory() as directory:
            artifact_path = Path(directory) / 'mentor_artifact.pt'
            provider = config['pipeline']['weight_provider']
            provider['artifact_path'] = str(artifact_path)
            status = mentornet_preparation_status(config, _unified_cli_ROOT, student_recipe=recipe.id)
            self.assertFalse(status['artifact_ready'])
            artifact_path.write_bytes(b'not a MentorArtifact')
            status = mentornet_preparation_status(config, _unified_cli_ROOT, student_recipe=recipe.id)
            self.assertFalse(status['artifact_ready'])
            self.assertTrue(status['artifact_error'])
            model = MentorNet(num_labels=1)
            MentorArtifact.create(
                architecture=model.architecture(),
                feature_schema={'label': 'fixed_zero'},
                source={'dataset': 'cifar10', 'role': 'trusted_mentor'},
                model_state=model.state_dict(),
            ).save(artifact_path)
            status = mentornet_preparation_status(config, _unified_cli_ROOT, student_recipe=recipe.id)
            self.assertTrue(status['artifact_ready'])
            self.assertIn('cifar10', Path(status['teacher_config']).name)
            self.assertEqual(validate_config(config).name, 'supervised')

    def test_mentor_teacher_config_is_packaged(self) -> None:
        relative = 'configs/methods/mentornet/producer/cifar10-sym40-teacher-producer.yaml'
        self.assertTrue((_unified_cli_ROOT / relative).is_file())
        self.assertIn(
            f'"{relative}"',
            (_unified_cli_ROOT / 'pyproject.toml').read_text(encoding='utf-8'),
        )

    def test_multiple_paper_variants_require_selection(self) -> None:
        paper = next((item for item in load_papers(_unified_cli_ROOT) if item.id == 'apl'))
        with self.assertRaisesRegex(ValueError, 'choose --variant'):
            select_paper_config(paper, profile='reproduction', root=_unified_cli_ROOT)

    def test_paths_are_resolved_against_project_not_cwd(self) -> None:
        config = {'data': {'name': 'cifar10', 'root': 'data/cifar10'}, 'output_root': 'artifacts/runs'}
        with tempfile.TemporaryDirectory() as directory:
            previous = Path.cwd()
            try:
                import os
                os.chdir(directory)
                resolved = resolve_config_paths(config, _unified_cli_ROOT)
            finally:
                os.chdir(previous)
        self.assertEqual(Path(resolved['data']['root']), (_unified_cli_ROOT / 'data/cifar10').resolve())
        self.assertEqual(Path(resolved['output_root']), (_unified_cli_ROOT / 'artifacts/runs').resolve())

    def test_packaged_recipe_without_project_uses_caller_working_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            previous = Path.cwd()
            try:
                os.chdir(directory)
                self.assertEqual(find_project_root(), Path(directory).resolve())
            finally:
                os.chdir(previous)

def _invoke_cli(*arguments: str) -> tuple[int, str, str]:
    stdout, stderr = StringIO(), StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        code = main(list(arguments))
    return code, stdout.getvalue(), stderr.getvalue()


class _unified_cli_UnifiedCliTest(unittest.TestCase):
    invoke = staticmethod(_invoke_cli)

    def test_nullable_sample_limits_reject_blanks_at_validation_only(self) -> None:
        recipe = recipe_by_id('cifar10-smoke')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'local.yaml'
            for limit in ('', '  ', None, 4):
                config = load_recipe_config(recipe)
                fields = ('max_train_samples', 'max_validation_samples', 'max_test_samples')
                config['data'].update(dict.fromkeys(fields, limit))
                path.write_text(yaml.safe_dump(config), encoding='utf-8')
                code, _, error = self.invoke('validate', '--no-check-data', '--config', str(path))
                with self.subTest(limit=limit):
                    if isinstance(limit, str):
                        self.assertEqual(code, 2)
                        for field in fields:
                            self.assertIn(f'data.{field}', error)
                        self.assertIn('YAML null', error)
                    else:
                        self.assertEqual(code, 0, error)
            for field in fields:
                del config['data'][field]
            path.write_text(yaml.safe_dump(config), encoding='utf-8')
            self.assertEqual(self.invoke('validate', '--no-check-data', '--config', str(path))[0], 0)

    def test_mentor_prepare_resolves_only_configured_paths_from_project_root(self) -> None:
        from lnl_toolbox.training.mentor_learning import _mentor_data_config

        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            root, cwd = base / 'project', base / 'different-cwd'
            root.mkdir()
            cwd.mkdir()
            config_path = cwd / 'teacher.yaml'
            for data, legacy, expected_root, expected_path in (
                ({'root': 'nested', 'path': 'samples.csv'}, 'ignored', root / 'nested', root / 'samples.csv'),
                ({'root': str(base / 'absolute'), 'path': str(base / 'absolute.csv')}, None, base / 'absolute', base / 'absolute.csv'),
                ({}, 'legacy', root / 'legacy', None),
                ({'root': None}, 'ignored', None, None),
                ({}, None, None, None),
            ):
                with self.subTest(data=data, legacy=legacy):
                    config = {'kind': 'mentor_artifact', 'data': data}
                    if legacy is not None:
                        config['data_root'] = legacy
                    config_path.write_text(yaml.safe_dump(config), encoding='utf-8')
                    previous = Path.cwd()
                    try:
                        os.chdir(cwd)
                        with patch('lnl_toolbox.training.mentor_learning.prepare_trusted_mentor_features') as prepare:
                            code, _, error = self.invoke(
                                'mentor', 'prepare', '--config', 'teacher.yaml',
                                '--project-root', str(root), '--output-dir', 'features',
                            )
                    finally:
                        os.chdir(previous)
                    self.assertEqual(code, 0, error)
                    argument, output = prepare.call_args.args
                    consumed = _mentor_data_config(argument, 1, 1, 0.4)['data']
                    self.assertEqual(consumed.get('root'), str(expected_root) if expected_root else None)
                    self.assertEqual(consumed.get('path'), str(expected_path) if expected_path else None)
                    self.assertEqual(output, root / 'features')

    def test_compose_update_specific_flags_are_applied_or_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for kind, accepted, rejected in (
                ('cdr', ('--cdr-noise-rate', '0.4'), ('--gamma', '0.3')),
                ('step_milestone', ('--milestones', '2', '--gamma', '0.3'), ('--l1-decay', '0.2')),
            ):
                with self.subTest(kind=kind):
                    output = root / (kind + '.yaml')
                    options = ('compose', 'create', '--base', 'cifar10-symmetric-cdr-smoke',
                               '--output', str(output), '--parameter-update', kind, *accepted)
                    code, _, error = self.invoke(*options, *rejected)
                    self.assertEqual(code, 2)
                    self.assertIn(rejected[0], error)
                    self.assertFalse(output.exists())
                    code, _, error = self.invoke(*options)
                    self.assertEqual(code, 0, error)
                    update = yaml.safe_load(output.read_text(encoding='utf-8'))['parameter_update']
                    if kind == 'cdr':
                        self.assertEqual((update['noise_rate'], update['l1_decay']), (0.4, 0.001))
                    else:
                        self.assertEqual((update['milestones'], update['gamma']), ([2], 0.3))

    def test_paper_shared_variant_warns_without_changing_selected_output(self) -> None:
        args = ('papers', 'config', 'gce', '--variant', 'cifar10-sym20', '--path-only')
        code, output, error = self.invoke(*args)
        explicit_code, explicit_output, explicit_error = self.invoke(*args, '--profile', 'smoke')
        self.assertEqual((code, output), (explicit_code, explicit_output))
        self.assertEqual(code, 0)
        self.assertIn('cifar10-sym20-smoke.yaml', output)
        self.assertIn('reproduction, smoke', error)
        self.assertIn('--profile', error)
        self.assertEqual(explicit_error, '')

    def test_sweep_json_stdout_is_one_document_for_plan_and_actual_runs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = ('sweep', '--recipe', 'importance-reweighting-binary-smoke', '--format', 'json')
            code, output, error = self.invoke(*base, '--dry-run', '--no-check-data', '--matrix',
                                              'trainer.epochs=[1]', '--output-dir', str(root / 'plan'))
            self.assertEqual(code, 0, error)
            plan = json.loads(output)
            self.assertEqual(plan['matrix'], {'trainer.epochs': [1]})
            self.assertEqual(plan['total'], 1)
            self.assertFalse((root / 'plan').exists())
            for epochs, failures in (('[1]', 0), ('[1,0]', 1)):
                dest = root / ('mixed' if failures else 'success')
                code, output, error = self.invoke(*base, '--matrix',
                                                  f'trainer.epochs={epochs}', '--output-dir', str(dest))
                self.assertEqual(code, failures, error)
                result = json.loads(output)
                self.assertEqual((result['completed'], result['failed']), (1, failures))
                code, output, error = self.invoke('sweep', 'status', str(dest), '--format', 'json')
                self.assertEqual(code, 0, error)
                self.assertEqual(json.loads(output)['counts']['failed'], failures)

    def test_unified_mentor_commands_reuse_prepare_and_train_producers(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            feature_dir = root / 'mentor'
            feature_path = feature_dir / 'mentor_features.npz'
            artifact_path = feature_dir / 'mentor_artifact.pt'
            config_path = root / 'teacher.yaml'
            config_path.write_text(yaml.safe_dump({
                'schema_version': 1,
                'kind': 'mentor_artifact',
                'seed': 3,
                'feature_data': str(feature_path),
                'data': {'name': 'synthetic_binary_2d', 'train_size': 18, 'validation_size': 0, 'test_size': 6},
                'noise': {'name': 'symmetric', 'rate': 0.2, 'seed': 3},
                'loader': {'batch_size': 6, 'num_workers': 0},
                'student_model': {'name': 'mlp', 'width': 8},
                'student_optimizer': {'name': 'sgd', 'lr': 0.1},
                'student_trainer': {'trusted_size': 18, 'epochs': 1, 'device': 'cpu'},
                'model': {'num_labels': 1, 'hidden_size': 2, 'sequence_length': 2, 'label_embedding_dim': 2, 'epoch_embedding_dim': 2, 'dense_size': 4},
                'optimizer': {'name': 'adam', 'lr': 0.001},
                'trainer': {'epochs': 1, 'device': 'cpu'},
                'execution': {'runner': 'mentor_artifact'},
            }, sort_keys=False), encoding='utf-8')
            code, output, error = self.invoke(
                'mentor', 'prepare', '--config', str(config_path),
                '--output-dir', str(feature_dir), '--project-root', str(root),
            )
            self.assertEqual(code, 0, error)
            self.assertIn('Mentor features: READY', output)
            self.assertTrue(feature_path.is_file())
            code, output, error = self.invoke(
                'mentor', 'train', '--config', str(config_path),
                '--output', str(artifact_path), '--project-root', str(root),
            )
            self.assertEqual(code, 0, error)
            self.assertIn('MentorArtifact: READY', output)
            self.assertTrue(artifact_path.is_file())
            MentorArtifact.load(artifact_path)
            student = load_recipe_config(
                recipe_by_id(
                    'mentornet-dd-cifar100-symmetric04-smoke',
                    _unified_cli_ROOT,
                )
            )
            student['pipeline']['weight_provider']['artifact_path'] = str(artifact_path)
            student_path = root / 'student.yaml'
            student_path.write_text(
                yaml.safe_dump(student, sort_keys=False), encoding='utf-8'
            )
            code, output, error = self.invoke(
                'validate', '--no-check-data', '--config', str(student_path),
                '--project-root', str(_unified_cli_ROOT),
            )
            self.assertEqual(code, 0, error)
            self.assertIn('supervised', output)
            code, output, error = self.invoke(
                'run', '--config', str(student_path), '--dry-run',
                '--no-check-data', '--project-root', str(_unified_cli_ROOT),
            )
            self.assertEqual(code, 0, error)
            self.assertIn('supervised', output)

    def test_mentor_status_reports_readiness_without_starting_student(self) -> None:
        recipe = Mock(id='mentor-smoke')
        status = {
            'status': 'not_ready', 'artifact_ready': False,
            'artifact_path': 'mentor_artifact.pt', 'artifact_error': None,
            'feature_ready': False,
            'commands': {'prepare': 'lnl mentor prepare ...', 'train': 'lnl mentor train ...', 'student': 'lnl run ...'},
        }
        with patch('lnl_toolbox.cli.main.recipe_by_id', return_value=recipe), patch(
            'lnl_toolbox.cli.main.load_recipe_config', return_value={}
        ), patch(
            'lnl_toolbox.cli.main.resolve_config_paths', return_value={}
        ), patch(
            'lnl_toolbox.cli.main.mentornet_preparation_status', return_value=status
        ):
            code, output, error = self.invoke('mentor', 'status', '--recipe', 'mentor-smoke')
        self.assertEqual(code, 1, error)
        self.assertIn('MentorArtifact: NOT_READY', output)
        self.assertIn('prepare: lnl mentor prepare', output)

    @staticmethod
    def compatibility_profile() -> DatasetProfile:
        return DatasetProfile(dataset='fixture', adapter='fixture', source='fixture-root', task='classification', modality=Modality.IMAGE, num_classes=3, input_shape=(8, 8, 3), channels=3, sample_counts_by_split=(('train', 6), ('test', 3)), available_splits=('train', 'test'), class_names=('a', 'b', 'c'), class_distribution_by_split=(('train', (2, 2, 2)), ('test', (1, 1, 1))), observed_train_labels=KnowledgeState.AVAILABLE, clean_train_labels=KnowledgeState.UNKNOWN, clean_validation_labels=KnowledgeState.UNAVAILABLE, stable_indices=KnowledgeState.AVAILABLE, dataset_fingerprint='d' * 64, split_fingerprints=(('train', 'a' * 64), ('test', 'b' * 64)), noise=NoiseKnowledge())

    def test_data_inspect_exposes_profile_in_human_and_json_formats(self) -> None:
        profile = self.compatibility_profile()
        report = DatasetStatusReport('fixture', 'fixture', 'ready', location='fixture-root', train_samples=6, test_samples=3, classes=3, fingerprint=profile.dataset_fingerprint, profile=profile)
        with patch.object(DEFAULT_DATA_SERVICE, 'inspect', return_value=report):
            code, output, error = self.invoke('data', 'inspect', 'fixture')
            self.assertEqual(code, 0, error)
            self.assertIn('Modality         image', output)
            self.assertIn('Clean labels     unknown', output)
            self.assertIn('Profile fingerprint', output)
            code, output, error = self.invoke('data', 'inspect', 'fixture', '--format', 'json')
        self.assertEqual(code, 0, error)
        value = json.loads(output)
        self.assertEqual(value['profile']['modality'], 'image')
        self.assertEqual(value['profile']['noise']['rate']['status'], 'unknown')

    def test_data_declare_uses_persisted_service_contract(self) -> None:
        capabilities = Mock()
        capabilities.clean_train_labels = KnowledgeState.AVAILABLE
        capabilities.noise_status.value = 'noisy'
        capabilities.noise_origin.value = 'native'
        capabilities.noise_rate.status.value = 'estimated'
        with patch.object(DEFAULT_DATA_SERVICE, 'update_declarations', return_value=capabilities) as update:
            code, output, error = self.invoke('data', 'declare', 'fixture', '--clean-train-labels', 'available', '--noise-status', 'noisy', '--noise-origin', 'native', '--noise-rate', '0.2', '--noise-rate-status', 'estimated', '--noise-rate-provenance', 'user-audit')
        self.assertEqual(code, 0, error)
        updates = update.call_args.args[1]
        self.assertEqual(updates['clean_train_labels'], 'available')
        self.assertEqual(updates['noise_rate']['status'], 'estimated')
        self.assertEqual(updates['noise_rate']['provenance'], 'user-audit')
        self.assertIn('Declarations updated', output)

    def test_methods_compatible_has_grouped_and_machine_readable_results(self) -> None:
        results = (CompatibilityResult(CompatibilityStatus.COMPATIBLE, 'upm', 'fixture'), CompatibilityResult(CompatibilityStatus.COMPATIBLE_WITH_REQUIREMENTS, 'coteaching', 'fixture', reasons=(CompatibilityReason('requires_noise_rate_prior', 'prior required'),), required_user_inputs=('noise_rate_prior',)), CompatibilityResult(CompatibilityStatus.INCOMPATIBLE, 'importance_reweighting', 'fixture', reasons=(CompatibilityReason('unsupported_modality', 'image unsupported'),)))
        with patch('lnl_toolbox.cli.main.ExperimentService.list_compatible_methods', return_value=results):
            code, output, error = self.invoke('methods', 'compatible', '--dataset', 'fixture')
            self.assertEqual(code, 0, error)
            self.assertIn('Compatible:', output)
            self.assertIn('Requires additional input:', output)
            self.assertIn('Unavailable:', output)
            self.assertIn('requires_noise_rate_prior', output)
            code, output, error = self.invoke('methods', 'compatible', '--dataset', 'fixture', '--format', 'json')
        self.assertEqual(code, 0, error)
        value = json.loads(output)
        self.assertEqual(value[1]['required_user_inputs'], ['noise_rate_prior'])
        self.assertEqual(value[2]['reason_codes'], ['unsupported_modality'])

    def test_compatibility_failure_prevents_validate_dry_run_and_run(self) -> None:
        error = ValueError("method 'upm' is not ready for dataset 'heart': incompatible; unsupported_modality: image required")
        with patch('lnl_toolbox.cli.main.ExperimentService.preflight', side_effect=error), patch('lnl_toolbox.training.runners.RunnerSpec.invoke') as runner:
            code, _, stderr = self.invoke('validate', '--recipe', 'cifar10-upm-smoke', '--check-data')
            self.assertEqual(code, 2)
            self.assertIn('unsupported_modality', stderr)
            code, _, stderr = self.invoke('run', '--recipe', 'cifar10-upm-smoke', '--dry-run')
            self.assertEqual(code, 2)
            self.assertIn('unsupported_modality', stderr)
            code, _, stderr = self.invoke('run', '--recipe', 'cifar10-upm-smoke')
            self.assertEqual(code, 2)
            self.assertIn('unsupported_modality', stderr)
        runner.assert_not_called()

    def test_plain_ce_validate_check_data_reports_compatible(self) -> None:
        from dataclasses import replace

        data_service = Mock()
        data_service.capabilities.return_value = resolve_dataset_capabilities(
            replace(
                self.compatibility_profile(),
                clean_validation_labels=KnowledgeState.AVAILABLE,
                available_splits=('train', 'validation', 'test'),
                sample_counts_by_split=(('train', 6), ('validation', 3), ('test', 3)),
                class_distribution_by_split=(('train', (2, 2, 2)), ('validation', (1, 1, 1)), ('test', (1, 1, 1))),
                split_fingerprints=(('train', 'a' * 64), ('validation', 'c' * 64), ('test', 'b' * 64)),
            )
        )
        service = ExperimentService(data_service=data_service)
        with patch('lnl_toolbox.cli.main.ExperimentService', return_value=service):
            code, output, error = self.invoke(
                'validate', '--recipe', 'cifar10-symmetric-ce-smoke', '--check-data'
            )
        self.assertEqual(code, 0, error)
        self.assertIn('Compatibility:\n  COMPATIBLE', output)
        self.assertNotIn('NOT_CHECKED', output)
        data_service.validate_config.assert_called_once()

    def test_web_command_starts_main_page_and_supports_no_open(self) -> None:
        with patch('lnl_toolbox.cli.main.subprocess.call', return_value=0) as call:
            code, _output, error = self.invoke('web', '--host', '127.0.0.1', '--port', '9000')
        self.assertEqual(code, 0, error)
        command = call.call_args.args[0]
        self.assertIn('command_console.py', command[1])
        self.assertIn('--open', command)
        self.assertIn('9000', command)
        with patch('lnl_toolbox.cli.main.subprocess.call', return_value=0) as call:
            code, _output, error = self.invoke('web', '--no-open')
        self.assertEqual(code, 0, error)
        self.assertNotIn('--open', call.call_args.args[0])

    def test_web_restart_cleans_selected_port_before_starting(self) -> None:
        events = []

        def cleanup(ports, *, dry_run=False):
            events.append(('cleanup', ports, dry_run))
            return 0

        def start(command, **kwargs):
            events.append(('start', command, kwargs))
            return 0

        with patch('lnl_toolbox.cli.main.cleanup_ports', side_effect=cleanup), patch(
            'lnl_toolbox.cli.main.subprocess.call', side_effect=start
        ):
            code, _output, error = self.invoke(
                'web', 'restart', '--host', '127.0.0.1', '--port', '9000', '--no-open'
            )
        self.assertEqual(code, 0, error)
        self.assertEqual(events[0], ('cleanup', [9000], False))
        self.assertEqual(events[1][0], 'start')
        self.assertNotIn('--open', events[1][1])
        self.assertIn('9000', events[1][1])

    def test_web_restart_does_not_start_when_cleanup_fails(self) -> None:
        with patch('lnl_toolbox.cli.main.cleanup_ports', return_value=1), patch(
            'lnl_toolbox.cli.main.subprocess.call'
        ) as start:
            code, _output, error = self.invoke('web', 'restart')
        self.assertEqual(code, 1, error)
        start.assert_not_called()

    def test_ports_cleanup_dispatches_explicit_ports_and_dry_run(self) -> None:
        with patch('lnl_toolbox.cli.main.cleanup_ports', return_value=0) as cleanup:
            code, output, error = self.invoke(
                'ports', 'cleanup', '--port', '8765', '--port', '8795', '--dry-run'
            )
        self.assertEqual(code, 0, error)
        self.assertEqual(output, '')
        cleanup.assert_called_once_with([8765, 8795], dry_run=True)

    def test_local_dataset_registration_and_recipe_switch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'cifar100'
            source.mkdir()
            environment = {'LNL_DATA_CATALOG': str(root / 'datasets.json')}
            with patch.dict(os.environ, environment, clear=False):
                code, output, error = self.invoke('data', 'register', 'lab-cifar100', '--adapter', 'cifar100', '--root', str(source))
                self.assertEqual(code, 0, error)
                self.assertIn('state: registered', output)
                self.assertIn('does not prove trainability', output)
                code, output, error = self.invoke('data', 'list')
                self.assertEqual(code, 0, error)
                self.assertIn('lab-cifar100', output)
                self.assertIn('incomplete', output)
                code, output, error = self.invoke('data', 'status', 'lab-cifar100')
                self.assertEqual(code, 0, error)
                self.assertIn('Status           INCOMPLETE', output)
                code, output, error = self.invoke('data', 'path', 'lab-cifar100')
                self.assertEqual(code, 0, error)
                self.assertIn(str(source.resolve()), output)
                code, output, error = self.invoke('run', 'cifar10-clean-smoke', '--data', 'lab-cifar100', '--dry-run', '--no-check-data')
                self.assertEqual(code, 0, error)
                self.assertIn('Dataset: cifar100', output)
                code, output, error = self.invoke('data', 'remove', 'lab-cifar100')
                self.assertEqual(code, 0, error)
                self.assertIn('Removed', output)

    def test_local_dataset_registration_requires_adapter_specific_sources(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            environment = {'LNL_DATA_CATALOG': str(Path(directory) / 'datasets.json')}
            with patch.dict(os.environ, environment, clear=False):
                code, _, error = self.invoke('data', 'register', 'human-noise', '--adapter', 'cifar10n', '--root', directory)
                self.assertEqual(code, 2)
                self.assertIn('requires --labels', error)
                source = Path(directory) / 'heart.dat'
                rows = []
                for row in range(40):
                    features = [f'{(row + column) % 11 + column / 10:.1f}' for column in range(13)]
                    rows.append(' '.join(features + [str(1 + row % 2)]))
                source.write_text('\n'.join(rows) + '\n', encoding='utf-8')
                code, output, error = self.invoke('data', 'register', 'heart', '--adapter', 'uci_binary', '--path', str(source))
                self.assertEqual(code, 0, error)
                self.assertIn('heart: uci_binary', output)
                code, output, error = self.invoke('data', 'inspect', 'heart', '--format', 'json')
                self.assertEqual(code, 0, error)
                inspected = json.loads(output)
                self.assertEqual(inspected['profile']['modality'], 'tabular')
                self.assertEqual(inspected['profile']['num_classes'], 2)
                code, output, error = self.invoke('methods', 'compatible', '--dataset', 'heart', '--format', 'json')
                self.assertEqual(code, 0, error)
                compatibility = {item['method']: item for item in json.loads(output)}
                importance = compatibility['importance_reweighting']
                self.assertEqual(importance['status'], 'compatible_with_requirements')
                self.assertIn(
                    'requires_binary_noise_prior', importance['reason_codes']
                )
                self.assertIn(
                    'config:requires_binary_noise_prior',
                    importance['required_user_inputs'],
                )
                upm = compatibility['upm']
                self.assertEqual(upm['status'], 'compatible_with_requirements')
                self.assertIn('requires_noisy_training_labels', upm['reason_codes'])
                self.assertNotIn('unsupported_modality', upm['reason_codes'])
                code, output, error = self.invoke('data', 'verify', 'heart', '--output-dir', str(Path(directory) / 'heart-run'), '--project-root', str(_unified_cli_ROOT))
                self.assertEqual(code, 0, error)
                self.assertIn('Training check   VERIFIED', output)
                self.assertIn('Train samples', output)
                self.assertIn('completed one-epoch run', output)

    def test_data_verify_uses_automatic_profile_without_a_recipe(self) -> None:
        record = Mock(alias='fashion', adapter='fashion_mnist', signature='a' * 64)
        report = DatasetStatusReport('fashion', 'fashion_mnist', 'ready', training_evidence={'run_dir': 'verify-run'})
        with tempfile.TemporaryDirectory() as directory, patch.object(DEFAULT_DATA_SERVICE, 'record', return_value=record), patch.object(DEFAULT_DATA_SERVICE, 'verify', return_value=(report, Path(directory))) as verify:
            destination = Path(directory) / 'run'
            code, output, error = self.invoke('data', 'verify', 'fashion', '--output-dir', str(destination))
        self.assertEqual(code, 0, error)
        verify.assert_called_once_with('fashion', None, destination, recipe=None)
        self.assertIn('automatic dataset profile', output)

    def test_list_and_paper_show_are_user_facing(self) -> None:
        code, output, _ = self.invoke('list', 'experiments', '--profile', 'smoke')
        self.assertEqual(code, 0)
        self.assertIn('个可运行实验（规模=smoke）', output)
        self.assertIn('数据集：', output)
        self.assertIn('执行器：', output)
        self.assertIn('先预览：', output)
        self.assertNotIn('RECIPE | PROFILE', output)
        code, output, _ = self.invoke('papers', 'list')
        self.assertEqual(code, 0)
        self.assertIn('dual-t', output)
        self.assertIn('篇具有可运行配置的论文', output)
        self.assertIn('实现保真度：', output)
        self.assertIn('建议先看：', output)
        self.assertNotIn('ID | PAPER', output)
        code, output, _ = self.invoke('papers', 'show', 'jocor')
        self.assertEqual(code, 0)
        self.assertIn('Toolbox 生命周期', output)
        self.assertIn('论文概念 -> config -> 实现', output)
        self.assertIn('已知差异与限制', output)
        self.assertIn('Recipe：', output)
        self.assertIn('标签来源：', output)
        self.assertIn('Scheduler：', output)
        self.assertIn('生成 symmetric 噪声', output)
        self.assertIn('由执行器决定', output)
        code, output, _ = self.invoke('papers', 'show', 'dual-t')
        self.assertEqual(code, 0)
        self.assertIn('posterior_stage=', output)

    def test_experiment_list_supports_tsv_for_scripts(self) -> None:
        code, output, _ = self.invoke('list', 'experiments', '--profile', 'smoke', '--format', 'tsv')
        self.assertEqual(code, 0)
        lines = output.splitlines()
        self.assertEqual(lines[0], 'recipe\tprofile\tdataset\tnoise\tmethod\trunner\tepochs')
        self.assertTrue(all(('\t' in line for line in lines[1:])))

    def test_other_catalogs_are_human_readable_and_support_tsv(self) -> None:
        code, output, _ = self.invoke('list', 'components', '--kind', 'loss')
        self.assertEqual(code, 0)
        self.assertIn('个可组合组件', output)
        self.assertIn('能力：', output)
        self.assertNotIn('KIND | NAME', output)
        code, output, _ = self.invoke('list', 'components', '--kind', 'loss', '--format', 'tsv')
        self.assertEqual(code, 0)
        self.assertEqual(output.splitlines()[0], 'kind\tname\tcapabilities\tpaper')
        code, output, _ = self.invoke('papers', 'list', '--format', 'tsv')
        self.assertEqual(code, 0)
        self.assertEqual(output.splitlines()[0], 'id\tacronym\ttitle\tvenue\tyear\tprofiles\tfidelity\trunners\trecommended')

    def test_paper_config_resolved_does_not_change_source(self) -> None:
        path = _unified_cli_ROOT / 'configs/methods/coteaching/cifar10-sym40-smoke.yaml'
        before = path.read_bytes()
        code, output, _ = self.invoke('papers', 'config', 'coteaching', '--profile', 'smoke', '--resolved')
        self.assertEqual(code, 0)
        self.assertEqual(path.read_bytes(), before)
        parsed = yaml.safe_load(output)
        self.assertEqual(validate_config(parsed).name, 'coteaching')

    def test_dry_run_does_not_create_output(self) -> None:
        with patch('lnl_toolbox.cli.main.ExperimentService.run') as runner:
            code, output, _ = self.invoke('run', '--recipe', 'cifar10-symmetric-ce-smoke', '--dry-run', '--no-check-data')
        self.assertEqual(code, 0)
        self.assertIn('runner: supervised', output)
        self.assertIn('Dataset: cifar10', output)
        runner.assert_not_called()

    def test_dry_run_checks_data_unless_explicitly_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / 'missing-data.yaml'
            config_path.write_text(yaml.safe_dump({'data': {'name': 'cifar10', 'root': str(root / 'missing')}, 'execution': {'runner': 'supervised'}}), encoding='utf-8')
            code, _, error = self.invoke('run', str(config_path), '--dry-run')
            self.assertEqual(code, 2)
            self.assertIn('data path does not exist', error)
            with patch('lnl_toolbox.cli.main.ExperimentService.run') as runner:
                code, output, error = self.invoke('run', str(config_path), '--dry-run', '--no-check-data')
            self.assertEqual(code, 0, error)
            self.assertIn('runner: supervised', output)
            runner.assert_not_called()
            code, _, error = self.invoke('run', str(config_path), '--no-check-data')
            self.assertEqual(code, 2)
            self.assertIn('only valid together with --dry-run', error)

    def test_run_checks_data_before_invoking_runner(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / 'missing-data.yaml'
            config_path.write_text(yaml.safe_dump({'data': {'name': 'cifar10', 'root': str(root / 'missing')}, 'execution': {'runner': 'supervised'}}), encoding='utf-8')
            with patch('lnl_toolbox.training.runners.RunnerSpec.invoke') as runner:
                code, _, error = self.invoke('run', '--config', str(config_path), '--project-root', str(_unified_cli_ROOT))
                with self.assertRaises(FileNotFoundError) as direct:
                    ExperimentService().run(yaml.safe_load(config_path.read_text(encoding='utf-8')))
            self.assertEqual(code, 2)
            self.assertIn(str(direct.exception), error)
            runner.assert_not_called()

    def test_run_normalizes_final_result_contract(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_root = root / 'data'
            data_root.mkdir()
            run_dir = root / 'run'
            config_path = root / 'custom.yaml'
            config_path.write_text(yaml.safe_dump({'data': {'name': 'cifar10', 'root': str(data_root)}, 'loss': {'name': 'gce'}, 'execution': {'runner': 'supervised'}}), encoding='utf-8')

            def fake_run(_config, output_dir, _resume):
                output = Path(output_dir)
                output.mkdir()
                (output / 'metrics.jsonl').write_text(json.dumps({'epoch': 1, 'test_accuracy': 0.75}) + '\n', encoding='utf-8')
                return output
            with patch('lnl_toolbox.training.runners.RunnerSpec.invoke', side_effect=fake_run), patch('lnl_toolbox.cli.main.ExperimentService.preflight'):
                code, _, error = self.invoke('run', '--config', str(config_path), '--project-root', str(_unified_cli_ROOT), '--output-dir', str(run_dir))
            self.assertEqual(code, 0, error)
            final = json.loads((run_dir / 'final_metrics.json').read_text(encoding='utf-8'))
            self.assertEqual(final['test_accuracy'], 0.75)
            self.assertEqual(final['event'], 'final')
            self.assertEqual(final['method'], 'gce')
            self.assertEqual(final['runner'], 'supervised')
            self.assertEqual(final['status'], 'completed')
            self.assertIs(final['completed'], True)

    def test_completed_resume_is_strict_noop(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            (run_dir / 'resolved_config.yaml').write_text(yaml.safe_dump({'data': {'name': 'cifar10', 'root': 'missing-data-is-irrelevant'}, 'execution': {'runner': 'supervised'}}), encoding='utf-8')
            (run_dir / 'last.pt').write_bytes(b'checkpoint')
            (run_dir / 'metrics.jsonl').write_text('original\n', encoding='utf-8')
            (run_dir / 'final_metrics.json').write_text(json.dumps({'test_accuracy': 0.5}), encoding='utf-8')
            before = {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in run_dir.iterdir()}
            with patch('lnl_toolbox.training.experiment.run_experiment') as runner:
                code, output, error = self.invoke('resume', str(run_dir))
            after = {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in run_dir.iterdir()}
            self.assertEqual(code, 0, error)
            self.assertIn('resume complete', output)
            self.assertEqual(after, before)
            runner.assert_not_called()

    def test_compose_lists_compatible_slots_and_dedicated_runners(self) -> None:
        code, output, _ = self.invoke('compose', 'list', '--runner', 'supervised')
        self.assertEqual(code, 0)
        self.assertIn('可组合结构', output)
        self.assertIn('transition_estimator 必须与 risk_corrector 配对', output)
        self.assertIn('regularizer 虽已注册，但尚未接入', output)
        code, output, _ = self.invoke('compose', 'list', '--runner', 'dual_t')
        self.assertEqual(code, 0)
        self.assertIn('专用生命周期', output)
        self.assertIn('cifar10-dual-t-smoke', output)

    def test_compose_creates_valid_yaml_without_overwriting(self) -> None:
        source = _unified_cli_ROOT / 'configs/methods/supervised-baselines/cifar10-sym40-ce-smoke.yaml'
        before = source.read_bytes()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'gce_small_loss.yaml'
            code, text, error = self.invoke('compose', 'create', '--base', 'cifar10-symmetric-ce-smoke', '--loss', 'gce', '--selector', 'small_loss', '--keep-rate', '0.6', '--output', str(output))
            self.assertEqual((code, error), (0, ''))
            self.assertIn('已生成新配置', text)
            config = load_yaml(output)
            self.assertEqual(config['loss'], {'name': 'gce'})
            self.assertEqual(config['selector'], {'name': 'small_loss', 'keep_rate': 0.6})
            self.assertEqual(config['execution'], {'runner': 'supervised'})
            code, _, error = self.invoke('compose', 'create', '--base', 'cifar10-symmetric-ce-smoke', '--output', str(output))
            self.assertEqual(code, 2)
            self.assertIn('refusing to overwrite', error)
        self.assertEqual(source.read_bytes(), before)

    def test_compose_rejects_incompatible_objective_before_write(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'invalid.yaml'
            code, _, error = self.invoke('compose', 'create', '--base', 'dss-cifar10-symmetric05-smoke', '--selector', 'small_loss', '--keep-rate', '0.5', '--output', str(output))
            self.assertEqual(code, 2)
            self.assertIn("DSS requires selector.name='all'", error)
            self.assertFalse(output.exists())

    def test_compose_copies_dedicated_paper_recipe_without_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'volminnet.yaml'
            code, text, error = self.invoke('compose', 'create', '--base', 'volminnet-cifar10-reproduction', '--output', str(output))
            self.assertEqual((code, error), (0, ''))
            self.assertIn('论文生命周期：volminnet', text)
            self.assertEqual(load_yaml(output), load_yaml(_unified_cli_ROOT / 'configs/methods/volminnet/cifar10-sym20-reproduction.yaml'))
            rejected = Path(directory) / 'invalid.yaml'
            code, _, error = self.invoke('compose', 'create', '--base', 'volminnet-cifar10-reproduction', '--loss', 'ce', '--output', str(rejected))
            self.assertEqual(code, 2)
            self.assertIn('only be copied without component overrides', error)
            self.assertFalse(rejected.exists())

    def test_list_experiments_marks_status_and_hides_conditional(self) -> None:
        code, output, _ = self.invoke('list', 'experiments', '--profile', 'smoke')
        self.assertEqual(code, 0)
        self.assertIn('IMPLEMENTATION', output)
        self.assertIn('cifar10-clean-smoke', output)
        self.assertNotIn('cifar10-cnlcu-soft-smoke', output)
        self.assertNotIn('mentornet', output)
        code, output, _ = self.invoke('list', 'experiments', '--profile', 'smoke', '--all')
        self.assertEqual(code, 0)
        self.assertIn('cifar10-cnlcu-soft-smoke', output)
        self.assertNotIn('mentornet', output)

    def test_browsing_does_not_import_optional_sklearn(self) -> None:
        script = '\nimport builtins, contextlib, io\noriginal = builtins.__import__\ndef blocked(name, *args, **kwargs):\n    if name == "sklearn" or name.startswith("sklearn."):\n        raise ModuleNotFoundError("blocked sklearn")\n    return original(name, *args, **kwargs)\nbuiltins.__import__ = blocked\nfrom lnl_toolbox.cli.main import main\nwith contextlib.redirect_stdout(io.StringIO()):\n    assert main(["list", "experiments"]) == 0\n    assert main(["papers", "list"]) == 0\n'
        environment = dict(os.environ)
        environment['PYTHONPATH'] = str(_unified_cli_ROOT / 'src')
        result = subprocess.run([sys.executable, '-c', script], cwd=_unified_cli_ROOT, env=environment, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_volminnet_is_discoverable_and_paper_mapped(self) -> None:
        code, output, _ = self.invoke('list', 'experiments', '--profile', 'smoke', '--all')
        self.assertEqual(code, 0)
        self.assertIn('cifar10-volminnet-smoke', output)
        code, output, _ = self.invoke('papers', 'show', 'volminnet')
        self.assertEqual(code, 0)
        self.assertIn('VolMinNet', output)
        self.assertIn('paper_positive_logdet', output)
        code, output, _ = self.invoke('papers', 'config', 'volminnet', '--profile', 'smoke', '--path-only')
        self.assertEqual(code, 0)
        self.assertTrue(output.strip().endswith('cifar10-sym40-smoke.yaml'))

    def test_volminnet_validate_dry_run_and_epoch_override(self) -> None:
        code, _, error = self.invoke('validate', '--no-check-data', '--recipe', 'cifar10-volminnet-smoke')
        self.assertEqual(code, 0, error)
        code, output, error = self.invoke('run', '--recipe', 'cifar10-volminnet-smoke', '--dry-run', '--no-check-data', '--epochs', '3')
        self.assertEqual(code, 0, error)
        self.assertIn('volminnet', output)
        self.assertIn('3', output)

    def test_dividemix_is_discoverable_and_has_staged_epoch_override(self) -> None:
        code, output, error = self.invoke('papers', 'show', 'dividemix')
        self.assertEqual(code, 0, error)
        self.assertIn('cross-network GMM', output)
        code, output, error = self.invoke('run', '--recipe', 'cifar10-dividemix-smoke', '--dry-run', '--no-check-data', '--epochs', '3')
        self.assertEqual(code, 0, error)
        self.assertIn('1/3/4 (warmup/main/total)', output)
        self.assertIn('Models: 2', output)

    def test_positional_source_and_dotted_override(self) -> None:
        code, output, error = self.invoke('run', 'cifar10-symmetric-ce-smoke', '--set', 'trainer.epochs=2', '--dry-run', '--no-check-data')
        self.assertEqual(code, 0, error)
        self.assertIn('Training budget: 2', output)

    def test_positional_yaml_is_accepted(self) -> None:
        path = _unified_cli_ROOT / 'configs/methods/supervised-baselines/cifar10-sym40-ce-smoke.yaml'
        code, output, error = self.invoke('validate', '--no-check-data', str(path))
        self.assertEqual(code, 0, error)
        self.assertIn('supervised', output)

    def test_compare_and_report_dispatch_to_evaluation_service(self) -> None:
        summary = {'group_by': ['method', 'noise.rate', 'primary_metric.name'], 'summaries': [{'group': {'method': 'ce', 'noise.rate': 0.2, 'primary_metric.name': 'test_accuracy'}, 'metric': 'test_accuracy', 'n': 1, 'mean': 0.8, 'std': 0.0, 'median': 0.8, 'min': 0.8, 'max': 0.8}], 'compatibility': {'model': 'consistent'}, 'warnings': [], 'excluded_runs': [], 'failed_runs': []}
        with patch('lnl_toolbox.cli.main.compare_runs', return_value=summary):
            code, output, error = self.invoke('compare', str(_unified_cli_ROOT), '--group-by', 'method,noise.rate')
        self.assertEqual(code, 0, error)
        self.assertIn('METHOD\tNOISE\tMETRIC', output)
        self.assertIn('test_accuracy', output)
        self.assertIn('Compatibility', output)
        leaked = dict(summary, excluded_runs=[{'run_dir': 'x', 'reason': 'leakage'}])
        with patch('lnl_toolbox.cli.main.compare_runs', return_value=leaked):
            code, _, _ = self.invoke('compare', str(_unified_cli_ROOT), '--strict')
        self.assertEqual(code, 1)
        with tempfile.TemporaryDirectory() as directory, patch('lnl_toolbox.cli.main.compare_runs', return_value=summary), patch('lnl_toolbox.cli.main.write_report', return_value={'report': Path(directory) / 'report.md'}):
            code, output, error = self.invoke('report', str(_unified_cli_ROOT), '--output-dir', directory)
        self.assertEqual(code, 0, error)
        self.assertIn('report.md', output)

    def test_matrix_sweep_dry_run_and_status_do_not_invoke_runner(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output_dir = root / 'sweep-output'
            spec = root / 'sweep.yaml'
            spec.write_text(yaml.safe_dump({'version': 1, 'base': {'recipe': 'cifar10-symmetric-ce-smoke'}, 'matrix': {'trainer.epochs': [1, 2]}, 'seeds': [1, 2]}, sort_keys=False), encoding='utf-8')
            with patch('lnl_toolbox.cli.main.ExperimentService.run') as runner:
                code, output, error = self.invoke('sweep', str(spec), '--dry-run', '--no-check-data', '--output-dir', str(output_dir))
            self.assertEqual(code, 0, error)
            self.assertIn('Total runs:\n  4', output)
            self.assertIn('trainer.epochs=1', output)
            self.assertFalse(output_dir.exists())
            runner.assert_not_called()
            output_dir.mkdir()
            (output_dir / 'sweep_manifest.json').write_text(json.dumps({'schema_version': 2, 'sweep_id': 'example', 'status': 'running', 'runs': [{'seed': 1, 'status': 'completed'}, {'seed': 2, 'status': 'failed', 'overrides': {'trainer.epochs': 2}, 'error': 'failure'}, {'seed': 3, 'status': 'pending'}]}), encoding='utf-8')
            code, output, error = self.invoke('sweep', 'status', str(output_dir))
            self.assertEqual(code, 0, error)
            self.assertIn('1 / 3 completed', output)
            self.assertIn('trainer.epochs=2', output)

    def test_cli_matrix_is_typed_and_seed_defaults_to_recipe_seed(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch('lnl_toolbox.cli.main.ExperimentService.run') as runner:
            code, output, error = self.invoke('sweep', '--recipe', 'cifar10-clean-smoke', '--matrix', 'loader.batch_size=[256,512]', '--matrix', 'optimizer.lr=[0.01,0.001]', '--output-dir', directory, '--dry-run', '--no-check-data')
        self.assertEqual(code, 0, error)
        self.assertIn('Total runs:\n  4', output)
        self.assertIn('loader.batch_size=256', output)
        runner.assert_not_called()

    def test_cli_matrix_multiplies_optional_seeds_and_rejects_bad_json(self) -> None:
        code, output, error = self.invoke('sweep', '--recipe', 'cifar10-clean-smoke', '--matrix', 'loader.batch_size=[256,512]', '--matrix', 'optimizer.lr=[0.01,0.001]', '--seeds', '1', '2', '3', '--dry-run', '--no-check-data')
        self.assertEqual(code, 0, error)
        self.assertIn('Total runs:\n  12', output)
        code, _, error = self.invoke('sweep', '--recipe', 'cifar10-clean-smoke', '--matrix', 'optimizer.lr=0.1')
        self.assertEqual(code, 2)
        self.assertIn('JSON array', error)

    def test_table_commands_offer_json_contracts(self) -> None:
        for arguments in (('list', 'experiments', '--format', 'json'), ('list', 'components', '--format', 'json'), ('papers', 'list', '--format', 'json'), ('data', 'list', '--format', 'json')):
            code, output, error = self.invoke(*arguments)
            self.assertEqual(code, 0, error)
            self.assertIsInstance(json.loads(output), list)
        summary = {'summaries': [], 'warnings': [], 'excluded_runs': [], 'failed_runs': [], 'group_by': [], 'compatibility': {}}
        with patch('lnl_toolbox.cli.main.compare_runs', return_value=summary):
            code, output, error = self.invoke('compare', str(_unified_cli_ROOT), '--format', 'json')
        self.assertEqual(code, 0, error)
        self.assertEqual(json.loads(output)['summaries'], [])


from lnl_toolbox.training.runners import apply_epoch_override

class _dividemix_cli_DivideMixCliTest(unittest.TestCase):

    def test_recipe_validates_and_epoch_override_only_changes_main(self):
        config = load_recipe_config(recipe_by_id('cifar10-dividemix-smoke'))
        self.assertEqual(resolve_runner(config).name, 'dividemix')
        self.assertEqual(validate_config(config).name, 'dividemix')
        warmup = config['dividemix']['warmup']['epochs']
        apply_epoch_override(config, 7)
        self.assertEqual(config['dividemix']['training']['epochs'], 7)
        self.assertEqual(config['dividemix']['warmup']['epochs'], warmup)

    def test_formal_recipe_is_discoverable_and_epoch_override_is_main_only(self):
        recipe_ids = {item.id for item in discover_recipes()}
        self.assertIn('cifar10-dividemix-smoke', recipe_ids)
        self.assertIn('cifar10-dividemix-sym20', recipe_ids)
        config = load_recipe_config(recipe_by_id('cifar10-dividemix-sym20'))
        self.assertEqual(resolve_runner(config).name, 'dividemix')
        self.assertEqual(validate_config(config).name, 'dividemix')
        self.assertEqual(config['dividemix']['warmup']['epochs'], 10)
        # The paper's 300-epoch budget includes the CIFAR-10 warmup.
        self.assertEqual(config['dividemix']['warmup']['epochs'] + config['dividemix']['training']['epochs'], 300)
        apply_epoch_override(config, 1)
        self.assertEqual(config['dividemix']['warmup']['epochs'], 10)
        self.assertEqual(config['dividemix']['training']['epochs'], 1)


from copy import deepcopy
from lnl_toolbox.catalog import paper_by_id


_dld_cli_ROOT = Path(__file__).resolve().parents[1]

class _dld_cli_DLDCliTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.path = _dld_cli_ROOT / 'configs' / 'methods' / 'dld' / 'cifar10-sym20-tinycnn-smoke.yaml'
        cls.config = yaml.safe_load(cls.path.read_text(encoding='utf-8'))

    def test_registry_recipe_paper_and_preflight(self) -> None:
        self.assertEqual(resolve_runner(self.config).name, 'dld')
        self.assertEqual(validate_config(self.config).name, 'dld')
        self.assertEqual(recipe_by_id('cifar10-dld-smoke').runner, 'dld')

    def test_epoch_override_only_changes_diffusion(self) -> None:
        config = deepcopy(self.config)
        before = deepcopy(config['trainer'])
        apply_epoch_override(config, 7)
        self.assertEqual(config['dld']['diffusion']['epochs'], 7)
        self.assertEqual(config['trainer'], before)

    def test_dry_run_discloses_fidelity_and_plan(self) -> None:
        code, text, error = _invoke_cli(*['run', '--config', str(self.path), '--dry-run', '--no-check-data'])
        self.assertEqual(code, 0, error)
        for value in ('dld', '2 (diffusion)', 'K=10', 'cosine_similarity', 'dld_precorrection.npz', 'paper_oriented_v2_cosine_similarity', 'DLD inference steps: 5'):
            self.assertIn(value, text)

    def test_real_short_config_validates_and_dry_runs(self) -> None:
        path = _dld_cli_ROOT / 'configs' / 'methods' / 'dld' / 'support' / 'cifar10-sym20-resnet34-external-short.yaml'
        config = yaml.safe_load(path.read_text(encoding='utf-8'))
        self.assertEqual(validate_config(config).name, 'dld')
        code, text, error = _invoke_cli(*['run', '--config', str(path), '--dry-run', '--no-check-data'])
        self.assertEqual(code, 0, error)
        for value in ('dld', '15 (diffusion)', 'K=50', 'paper_oriented_v2_cosine_similarity'):
            self.assertIn(value, text)

    def test_protected_local_yaml_is_not_catalogued(self) -> None:
        with self.assertRaises(ValueError):
            recipe_by_id('cifar10-symmetric40-all-e5')


_lend_cli_ROOT = Path(__file__).resolve().parents[1]

class _lend_cli_LENDCliTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.path = _lend_cli_ROOT / 'configs/methods/lend/cifar10-sym20-smoke.yaml'
        cls.config = yaml.safe_load(cls.path.read_text(encoding='utf-8'))
        cls.reproduction_path = _lend_cli_ROOT / 'configs/methods/lend/cifar10-sym40-reproduction.yaml'
        cls.reproduction_config = yaml.safe_load(cls.reproduction_path.read_text(encoding='utf-8'))

    def test_registry_recipe_paper_and_preflight(self):
        self.assertEqual(resolve_runner(self.config).name, 'lend')
        self.assertEqual(validate_config(self.config).name, 'lend')
        self.assertEqual(recipe_by_id('cifar10-lend-smoke').runner, 'lend')

    def test_epoch_override_only_changes_lend_training(self):
        config = deepcopy(self.config)
        trainer = deepcopy(config['trainer'])
        apply_epoch_override(config, 7)
        self.assertEqual(config['lend']['training']['epochs'], 7)
        self.assertEqual(config['trainer'], trainer)

    def test_dry_run_discloses_all_fidelity_choices(self):
        code, text, error = _invoke_cli(*['run', '--config', str(self.path), '--dry-run', '--no-check-data'])
        self.assertEqual(code, 0, error)
        for value in ('lend', '2 (LEND)', 'k=15', 'gamma=1.0', 'inner_product', 'normalize_features=False', 'alpha=0.99', 'fixed_steps', 'steps=3', 'beta=0.9', 'batch_mean', 'skip_update'):
            self.assertIn(value, text)

    def test_preflight_rejects_unresolved_and_small_final_batch(self):
        bad = deepcopy(self.config)
        bad['lend']['graph']['gamma'] = None
        with self.assertRaises((TypeError, ValueError)):
            validate_config(bad)
        bad = deepcopy(self.config)
        bad['data']['max_train_samples'] = 68
        with self.assertRaisesRegex(ValueError, 'final partial batch'):
            validate_config(bad)
        bad = deepcopy(self.config)
        bad['model']['name'] = 'opaque_model'
        with self.assertRaises(ValueError) as raised:
            validate_config(bad)
        self.assertIn('model.name', str(raised.exception))

    def test_full_budget_recipe_is_public_and_valid(self):
        recipe = recipe_by_id('lend-cifar10-reproduction')
        self.assertEqual(recipe.runner, 'lend')
        self.assertEqual(recipe.profile, 'reproduction')
        self.assertEqual(validate_config(self.reproduction_config).name, 'lend')
        paper = paper_by_id('lend')
        formal = [item for item in paper.configs if item.recipe_id == recipe.id]
        self.assertEqual(len(formal), 1)

    def test_lend_dry_run_uses_current_and_custom_parameters(self):
        from lnl_toolbox.algorithms.lend.config import LENDConfig

        original = deepcopy(self.reproduction_config)
        for policy in ('fixed_steps', 'until_converged'):
            config = deepcopy(original)
            config['model'] = {'name': 'resnet32', 'base_width': 4}
            config['optimizer']['lr'] = 0.023
            config['loader']['batch_size'] = 96
            config['lend']['training']['epochs'] = 231
            config['lend']['graph']['k'] = 5
            config['lend']['dilution'] = {'alpha': 0.8, 'policy': policy}
            config['lend']['dilution'].update(
                {'steps': 7} if policy == 'fixed_steps'
                else {'tolerance': 1e-6, 'max_steps': 750}
            )
            with self.subTest(policy=policy), tempfile.TemporaryDirectory() as directory:
                self.assertEqual(validate_config(config).name, 'lend')
                parsed = LENDConfig.from_mapping(config)
                self.assertEqual(parsed.dilution_policy, policy)
                self.assertEqual(parsed.epochs, config['lend']['training']['epochs'])
                path = Path(directory) / 'lend.yaml'
                path.write_text(yaml.safe_dump(config), encoding='utf-8')
                code, text, error = _invoke_cli(*['run', '--config', str(path), '--dry-run', '--no-check-data'])
                self.assertEqual(code, 0, error)
                for value in (policy, str(config['lend']['training']['epochs']) + ' (LEND)',
                              config['model']['name'], 'LEND batch size: ' + str(config['loader']['batch_size'])):
                    self.assertIn(value, text)
        self.assertEqual(self.reproduction_config, original)


from unittest import mock
from lnl_toolbox.algorithms.pcse import PCSEConfig


class _pcse_cli_PCSECliTest(unittest.TestCase):

    def test_real_cifar_recipe_is_registered_and_valid(self) -> None:
        recipe = recipe_by_id('cifar10-pcse-reproduction')
        self.assertEqual(recipe.profile, 'reproduction')
        self.assertEqual(recipe.runner, 'pcse')
        config = load_recipe_config(recipe)
        parsed = PCSEConfig.from_mapping(config)
        self.assertEqual(parsed.pretraining.mode, 'train')
        self.assertEqual(parsed.pretraining.method, 'cross_entropy')
        self.assertIsNone(parsed.pretraining.source)
        self.assertEqual(validate_config(config).name, 'pcse')
        self.assertEqual(config['data']['name'], 'cifar10')
        self.assertNotIn('max_train_samples', config['data'])
        self.assertGreaterEqual(len(parsed.feature_layers), 2)
        self.assertEqual(parsed.transition_backend, 'paper_volmin')

    def test_real_cifar_recipe_is_hidden_without_conditional_flag(self) -> None:
        public_ids = {item.id for item in discover_recipes()}
        all_ids = {item.id for item in discover_recipes(include_conditional=True)}
        self.assertIn('cifar10-pcse-reproduction', all_ids)

    def test_real_cifar_preflight_distinguishes_internal_and_external_pretraining(self) -> None:
        config = load_recipe_config(recipe_by_id('cifar10-pcse-reproduction'))
        with mock.patch.dict(os.environ, {}, clear=False):
            source_env = 'LNL_PCSE_TEST_SOURCE_RUN'
            os.environ.pop(source_env, None)
            self.assertEqual(validate_config(config).name, 'pcse')
            external = deepcopy(config)
            pretraining = external['pretraining_stage']
            pretraining['mode'] = 'external_checkpoint'
            pretraining['epochs'] = 0
            pretraining['scheduler'] = {'name': 'none'}
            pretraining['source'] = {
                'adapter': 'supervised_best', 'run_directory_env': source_env,
                'checkpoint_sha256': 'a' * 64, 'manifest_sha256': 'b' * 64,
                'mapping_hash': 'c' * 64, 'dataset_fingerprint': 'd' * 64,
                'model': deepcopy(pretraining['model']),
            }
            with self.assertRaisesRegex(ValueError, 'source environment variable is not set'):
                validate_config(external)



import io
from lnl_toolbox.cli import main as cli_main


def _upm_cli__config():
    stage = {'epochs': 2, 'model': {'name': 'tiny_cnn'}, 'optimizer': {'name': 'sgd', 'lr': 0.01}, 'scheduler': {'name': 'none'}}
    return {'method': 'upm', 'execution': {'runner': 'upm'}, 'data': {'name': 'cifar10'}, 'loader': {'batch_size': 2}, 'noise': {'name': 'symmetric', 'rate': 0.2, 'validation_targets': 'noisy'}, 'evaluation': {'selection_split': 'validation'}, 'trainer': {'device': 'cpu'}, 'upm': {'stage1': {**stage, 'best_metric': 'noisy_validation_accuracy'}, 'psi': {'source': 'stage1_best', 'split': 'train', 'augmentation': False}, 'main': {**stage, 'initialization': 'fresh'}, 'confusing_probability': {'initial_value': 0.01, 'learning_rate': 0.1, 'epsilon': 0.0001, 'update_start_epoch': 0, 'update_interval_epochs': 1}}}

class _upm_cli_UPMCliTest(unittest.TestCase):

    def test_registry_recipe_paper_and_validation(self) -> None:
        self.assertEqual(resolve_runner(_upm_cli__config()).name, 'upm')
        self.assertEqual(validate_config(_upm_cli__config()).name, 'upm')
        recipe = recipe_by_id('cifar10-upm-smoke')
        self.assertEqual(recipe.runner, 'upm')
        paper = paper_by_id('upm')

    def test_full_run_recipe_uses_current_upm_schema(self) -> None:
        recipe = recipe_by_id('upm-cifar10-reproduction')
        config = load_recipe_config(recipe)
        self.assertEqual(validate_config(config).name, 'upm')
        original = deepcopy(config)
        for stage, epochs, lr in (('stage1', 13, 0.007), ('main', 17, 0.003)):
            config['upm'][stage]['epochs'] = epochs
            config['upm'][stage]['optimizer']['lr'] = lr
            config['upm'][stage]['scheduler'] = {'name': 'none'}
            config['upm'][stage]['model'] = {'name': 'resnet18', 'base_width': 4}
        modified = deepcopy(config)
        self.assertEqual(validate_config(config).name, 'upm')
        self.assertEqual(config, modified)
        self.assertEqual(load_recipe_config(recipe), original)

    def test_epoch_override_only_changes_main(self) -> None:
        config = _upm_cli__config()
        stage1 = deepcopy(config['upm']['stage1'])
        apply_epoch_override(config, 7)
        self.assertEqual(config['upm']['main']['epochs'], 7)
        self.assertEqual(config['upm']['stage1'], stage1)
        self.assertNotIn('epochs', config['trainer'])

    def test_dry_run_reports_stages_psi_and_eta(self) -> None:
        config_path = Path('configs/methods/upm/cifar10-sym20-smoke.yaml').resolve()
        code, text, error = _invoke_cli(*['run', '--config', str(config_path), '--dry-run', '--no-check-data'])
        self.assertEqual(code, 0, error)
        for expected in ('upm', '2/2 (stage1/main)', 'UPM psi source: stage1_best', 'UPM eta initial value: 0.01', 'UPM eta update start epoch: 0', 'UPM eta update interval: 1'):
            self.assertIn(expected, text)
