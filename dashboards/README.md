# Dashboard

Self-hosted observability dashboard for Modal Dojo. Aggregates training
runs and eval results from the `modal-dojo-metadata` Modal Volume into
a single Svelte SPA served by a Modal ASGI endpoint.

Deploy your own copy:

```bash
modal deploy dashboards/app.py
```

Modal prints the URL where the dashboard is served.

## Custom trajectory viewer

The rollout detail page includes a default `TrajectoryViewer.svelte` that
renders the conversation (messages, thinking, tool calls, and eval report).
It is environment-agnostic; replace it for a deployment with your own Svelte
component:

```bash
modal-dojo setup --trajectory-viewer ./MyTrajectoryViewer.svelte
```

The component is mounted over
`dashboards/frontend/src/components/TrajectoryViewer.svelte` before Vite
builds the dashboard. It receives these props:

- `sample`: the selected normalized sample.
- `samples`: all samples in the selected rollout/prompt group.
- `trajectory`: `sample.metadata.trajectory_messages`.
- `rewardEvents`: `sample.reward_events` when emitted.
- `rollout`: the expanded `TrainingRolloutResult`.
- `run`: the current `TrainingRun` summary.

The override path is saved in `~/.modal-dojo.toml`, so later `setup` or
password redeploys keep using it. To restore the built-in viewer, run
`modal-dojo setup --no-trajectory-viewer`.

## Run-scoped dashboard components

For a component that belongs to one run, attach it after launch instead of
changing the global dashboard setup:

```python
from modal_dojo import DashboardComponent, TrainingRun

run = TrainingRun.from_id("bristled-pine-a7c3e91d4b")
run.add_dashboard_component(
    name="my-viewer",
    component_type=DashboardComponent.TRAJECTORY_VIEWER,
    from_path="./MyTrajectoryViewer.svelte",
)
```

The source is stored content-addressably in the
`modal-dojo-dashboard-overlay` Modal Volume, with a per-run association
record under `runs/<training_run_id>/<name>.json`. The immutable artifact
manifest is also associated with the run under
`metadata.dashboard_components`. The dashboard mounts this Volume, verifies
the source against the manifest's `sha256`, and compiles the selected Svelte
component on demand in a separate Modal function that has no secrets or
Volumes. The compiled component is served as a self-contained page and
rendered in a sandboxed `<iframe>` (opaque origin, no network access), so it
receives its props over `postMessage` and cannot use the dashboard's
credentials. The built-in viewer remains the fallback when no run-scoped
component is available (or compilation fails). If several names are attached
for the same component type, the most recently attached one is used.

## Custom training program reporting

Spindle and custom `TinkerProgram` runs default to a scalar-metrics summary.
Metric names are unrestricted: a program does not need to emit `train/loss`
or use a particular training algorithm. Programs with recorded rollout
samples default to the rollout summary. The cookbook RL adapter declares
`training_type="rl"` and keeps the rollout view; existing SFT runs keep their
loss summary.

Any launcher can select a summary explicitly through the persisted run config:
`config["reporting"] = {"summary": "metrics"}`. Supported values are `metrics`,
`rollouts`, and `loss` (the latter charts `train/loss`). This display setting is
independent of the training algorithm and does not discard recorded rollouts.

Custom Spindle programs report progress with `ctx.report_progress(current,
total=None)`, where `current` is the number of successfully completed training
steps. For example:

```python
ctx.report_progress(0, total=steps)
for step in range(steps):
    with ctx.phase("train", step):
        metrics = await train_step(client)
    ctx.report_progress(step + 1, total=steps)
    ctx.log_metrics(step, **metrics)
```

Metric log indices, evaluations and checkpoint names do not imply completed
training steps. Omit `total` for an unknown horizon; the dashboard then shows
only the completed count. Other launchers can use the same framework-status
API with `progress_current`, `progress_total`, and `progress_unit="step"`.
These values are persisted in `metadata.framework_progress`. Historical runs
without those counters remain unknown until their producer backfills that
standard metadata; the dashboard does not parse algorithm-private schemas.
