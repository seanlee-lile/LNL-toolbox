# Local Web console

The Web console is optional. Use it for interactive dataset selection, parameter
editing and review, and visualization of running experiments. The
[CLI user guide](../docs/toolbox-usage-manual.md) explains experiment semantics
shared by both interfaces.

## Start and stop

From an installed **source checkout** (see the
[README](../README.md#install-and-run-your-first-experiment)), run:

```sh
lnl web --host 127.0.0.1 --port 8765
```

Open <http://127.0.0.1:8765/> if it does not open automatically.
Use `--no-open` to launch without opening the browser. The recipe YAML
editor is also available at `/recipe`. A standalone wheel does not include
everything needed to launch the main console. Use loopback for local access.
If the port is occupied, choose another; use `lnl web restart --help` only
when restarting your existing local listener.

## Review and run

1. In **Start**, choose or inspect a local dataset, select its noise setting,
   then choose a method. The interface distinguishes a matching recipe from a
   Toolbox-adapted configuration.
2. Edit a draft and run **Review**. Input shape and model suggestions do not
   silently select a new model. Check the effective data split, phase budget,
   learning rates, and resource readiness before confirming.
3. Save or run the reviewed configuration; if the draft changes, review it
   again. Built-in recipes are not overwritten. A missing resource can block
   launch even when a config file exists; see the
   [method evidence index](../papers/README.md) for method-specific inputs.

The terminal editor and Web share parameter definitions and draft validation.
The standalone CLI remains available for scripts, server jobs and expert
overrides. Generated Sweep operations use structured parameters; copied command
previews use POSIX shell quoting and may need adaptation in PowerShell. The
buttons submit without that copy-and-paste step.

## Logs, progress and results

The permanent output area displays stdout/stderr; use it to see failures and
their diagnostics. Cancellation is distinct from failure. Progress and ETA,
when available, refer to the stated phase or fold rather than the entire run.
Check the displayed split before interpreting an accuracy value. Resume and
comparison use the same run artifacts as CLI; see
[Inspect and resume a run](../docs/toolbox-usage-manual.md#4-inspect-and-resume-a-run).
