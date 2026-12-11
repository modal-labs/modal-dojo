---
order: 1
---

# Observability dashboard

When doing RL post-training, experiment management and observability are particularly tricky. While all metrics are captured by the [underlying framework](https://miles.radixark.com/docs), the observability dashboard gives you a live view of the most important information; for example, reward curves, score/advantage distributions, traces, and step timing.

Since it's just a [Modal App](https://modal.com/docs/guide/apps), you can get a dedicated dashboard for your workspace with:

```bash
modal-dojo setup
```

Note that you'll have to rerun this command when you bump your `modal-dojo` version.

Once deployed, open the dashboard any time with the command below, which also logs you in:

```bash
modal-dojo open
```

The first `modal-dojo setup` asks how to protect the dashboard, with a password as the default; if `.train()` deploys it first, it generates a password and prints it once. To change this later, pass `--[no-]password` or `--[no-]proxy-auth` to `modal-dojo setup`. To change the password:

```bash
modal-dojo set-password
```

## At a glance

The landing page lists every training run in your workspace:

![Training runs list with annotated components](https://modal-cdn.com/cdnbot/runs-3ncqocknt_51d0b014.webp)

You can easily see:

1. Status of all your runs.
2. Live progress of each run.

## Per run

Click any run to see a detailed view:

![Run summary tab with annotated components](https://modal-cdn.com/cdnbot/summary-4frve6mu8_328deaa6.webp)

Some highlights:

1. Per-step breakdown of wall-clock time for the run; see more below.
2. Mean reward of all rollouts per step; [past returns do not guarantee future results](https://russellinvestments.com/us/blog/past-performance-no-guarantee-future-results).
3. Score distribution and advantage charts; useful for spotting reward collapse (all-equal rewards) long before the mean flatlines.

Runs launched with `max_tokens_per_gpu="auto"` (or `micro_batch_size="auto"`) also get a **Batch size inference** section showing `inferred_batch_size_result`: the `max_tokens_per_gpu` (or `micro_batch_size`) value the gym settled on after halving on each OOM, along with how many attempts it took.

The step and substep timeline is the dashboard's built-in profiler. Each step is segmented by:

- Generate rollouts: sampling from the inference engine.
- Offload rollout/train: moving weights between the rollout and training engines.
- Compute log probs: forward passes for the RL objective.
- Train model: the actual gradient steps.
- Optimizer step, checkpoint save, weight sync: bookkeeping that keeps the rollout engine on-policy.

You can scroll to zoom and drag to pan for precise viewing.

Some tips:

- A healthy GRPO step is usually dominated by rollout generation and model training.
- If rollout generation duration grows step over step, look at rollout lengths as responses may be hitting the max length.
- If weight syncing or the offload substeps dominate, the cluster shape is likely misconfigured for the model size.

Custom phases emitted by your code (e.g., a custom reward function) appear as their own markers for easy debugging and tracking.

The Metrics tab charts every scalar the run reports, grouped by namespace:

![Metrics tab with annotated components](https://modal-cdn.com/cdnbot/metrics-1jomskpp4_746f3dbe.webp)

1. Metric namespaces: `perf`, `rollout`, and `train`.
2. One chart per reported metric.

## Per rollout

You can even inspect each rollout to quickly debug poor performance:

![Rollouts tab with annotated components](https://modal-cdn.com/cdnbot/rollouts-2k11urb7a_8fe92fcf.webp)

You'll see:

1. Same timeline but for each step.
2. Reward distribution across all rollouts. A healthy run is represented as a bimodal distribution for the majority of the run, while an unhealthy one will gravitate towards one end or the other before training has completed. Pictured above is one indicative of the end of a run, as most rollouts have already saturated the reward.
3. Per-rollout trace that shows the full prompt, the system message, the model's thinking, every conversation turn, and the reward.

## Externally stored conversations

When a trainer reports metrics to Dojo but keeps full conversations in another
store, install a source with the dashboard's normal setup command:

```bash
modal-dojo setup --rollout-source /absolute/path/to/rollout_source.py
```

This is trusted deployment code, running with the dashboard's credentials. The
single, self-contained Python file is copied into the image; it may use the
standard library, Modal, and Dojo. It must export `create_rollout_source()`,
returning an object implementing `DashboardRolloutSource` from
`modal_dojo.common.dashboard_rollouts`:

- `async enrich_summaries(run, summaries, metrics)` returns the summary list,
  setting sample counts for available external conversations. `metrics` contains
  exact steps, before chart downsampling. Keep this operation lightweight.
- `async get_rollout(run, rollout_id)` returns a `TrainingRolloutResult`-shaped
  dictionary with matching `training_run_id`, `rollout_id`, and a `samples` list,
  or `None` when no external rollout exists. Raise on incomplete/transient reads;
  the API returns 503 so the UI can retry. Bound any source-side caches.

The source supplements metrics-only rollout records. Existing Dojo samples take
precedence. Both routes retain the dashboard's authentication. Conversation data
is read on demand and is not copied into Dojo's metadata store. The dashboard
allocates 4 GiB when a source is configured to accommodate large conversations.

The local source path is saved for subsequent deployments. Keep that file
available when upgrading Dojo. Remove the integration with
`modal-dojo setup --no-rollout-source`. No source code is loaded from run metadata.

## Logs

Logs live in the Modal dashboard; a run's Logs tab opens its Modal app page.

## Housekeeping

Metadata from old failed or cancelled runs will accumulate in the dashboard over time. See what will be removed with:

```bash
modal-dojo cleanup --older-than-days 7 --dry-run
```

Then execute:

```bash
modal-dojo cleanup --older-than-days 7
```
