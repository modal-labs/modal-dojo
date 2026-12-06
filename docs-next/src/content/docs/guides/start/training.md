---
order: 3
---

# Training in the Modal Dojo

Once you have your model, dataset, and training recipe, you're ready to start training:

```python
config = TrainConfig(
    model=model,
    dataset=dataset,
    recipe=recipe,
)
run = config.launch()

print(f"Run ID: {run.training_run_id}")
print(f"Modal App: {run.modal_app_id}")
print(f"Modal App URL: {run.modal_app_url}")
```

The training run will continue in the background entirely on Modal-managed infrastructure, so sit back and relax! At any time, you can easily observe its progress on the [Modal Dojo dashboard](https://dojo.modal.dev/guides/dashboard) or with the [CLI](https://dojo.modal.dev/reference/cli).

## Changing a running job's stop step

Slime and Miles runs launched with dynamic stopping support can checkpoint and
exit after a different rollout step while training is running. For example, a
run configured for 50 steps can be shortened to 30:

```python
from modal_dojo import TrainingRun

run = TrainingRun.from_id("your-run-id")
request = run.stop_at(30)
status = run.control_status()
print(status.request_status)  # pending, acknowledged, stopping, checkpointed, stopped
```

The CLI exposes the same operations using your Modal credentials:

```bash
modal-dojo run stop your-run-id --at-step 30
modal-dojo run control your-run-id --json
```

Step numbers are absolute and one-based, matching the dashboard's rollout
steps, not individual optimizer updates. The trainer finishes the current
update before checking the target. If the requested step has already passed,
the reported final step can be later than the target. Async training may drain
one prefetched rollout without training on it.

You can revise the target before stopping begins, up to the original horizon.
The original recipe and learning-rate schedule stay unchanged. The last request
the driver observes wins; a submission receipt does not mean the driver has
accepted it. Compare request IDs in the control status when multiple callers
are changing the target. A request racing shutdown can be reported as
`not_applied`.

Stopping forces the framework's synchronous checkpoint path, including when
the normal save interval would skip that step. The run becomes `stopped` with
`terminal_reason=requested_stop_step` only after checkpointing and framework
cleanup succeed. Checkpoint or cleanup failures remain failures. Retries of
the same run retain its acknowledged target; a new run ID starts fresh.

The training driver must have started before it can accept a target. Older runs
already in progress cannot gain this capability retroactively, and runs with
checkpoint saving disabled reject graceful stop requests. Unsupported framework
loop layouts fail image construction explicitly.

## Handling checkpoints

After the run has completed, you'll likely want to get its saved checkpoints (which are stored on a [Modal Volume](https://modal.com/docs/guide/volumes)) to either deploy them as an [Endpoint](https://modal.com/docs/guide/endpoints) or continue training with a new configuration.

Note that you can always access runs by their ID:

```python
run = TrainingRun.from_id("bristled-pine-a7c3e91d4b2")
```

While the run is in-progress, you can poll for the latest checkpoint:

```python
import time

with config.launch() as run:
    checkpoint = None
    while True:
        done = run.done()
        latest = run.latest_checkpoint()
        if latest is not None and latest != checkpoint:
            checkpoint = latest
        if done:
            break
        time.sleep(30)
```

Now, we could do offline evals:

```python
deployment = Endpoint.launch(
    model, checkpoint, unauthenticated=True, recreate_if_existing=True
)
deployment.wait_until_ready()
print(f"trained model deployed to {deployment.url}")


def score(response, label):
    return 1 if response==label else 0


def run_eval(deployment, max_concurrency: int = 2) -> float:
    from concurrent.futures import ThreadPoolExecutor

    def _score_one(example):
        prompt = example["prompt"][0]["content"]
        msg = deployment.chat(
            [{"role": "user", "content": prompt}],
        )
        response = msg.get("content") or msg.get("reasoning_content") or ""
        return score(response, example["label"])

    with ThreadPoolExecutor(max_workers=max_concurrency) as executor:
        scores = list(executor.map(_score_one, eval_dataset.rows()))
    percent_correct = (
        len([s for s in scores if s == 1]) / len(scores) if scores else float("nan")
    )
    return percent_correct

print("running trained model evaluation...")
correct = run_eval(deployment)
print(f"percent correct: {correct:.1%}")
```

### Serving a LoRA checkpoint

A Miles native-LoRA run saves adapters, not full weights, so `run.checkpoints()` lists them with `CheckpointType.lora`. Endpoints load full weights only. Serve an adapter on its base model with `CustomDeployment`, on the same SGLang build and settings the run's rollout engines used:

```python
run = TrainingRun.from_id("bristled-pine-a7c3e91d4b2")
checkpoint = run.latest_checkpoint()  # CheckpointType.lora

deployment = CustomDeployment.launch(
    run.model,  # the base model for a LoRA run
    checkpoint,
    recipe=SglangRecipe.from_training_run(run, min_containers=1),
)
deployment.wait_until_ready(timeout=40 * 60)
print(deployment.chat([{"role": "user", "content": "Hello"}]))
deployment.stop()
```

`SglangRecipe.from_training_run` serves on the image the run's containers used (`run.image_id`), with its GPUs per rollout engine and its `sglang_*` settings. The server passes the settings its SGLang accepts as server arguments and skips trainer-only ones. Keyword arguments override any of them, such as a longer `context_length`. An adapter can depend on that build: one that also trains MoE expert weights may not load on a stock SGLang image. For a run launched before runs recorded their image, pass `sglang_image="im-..."`.

The first launch converts the adapter's rank shards to a PEFT adapter beside it (`iter_*/adapter_hf`); later launches reuse it. The server applies the adapter when a request's `model` is `deployment.request_model` (`<served name>:<iter_*>`), which `chat` and `generate` send. Requests for `deployment.served_model_name` alone get the base model from the same server.

An adapter exported some other way, already in PEFT form (`adapter_config.json` and `adapter_model.safetensors`), works the same way from its volume and path:

```python
checkpoint = Checkpoint.from_volume("my-checkpoints", "run-7/iter_0000199/adapter")
```

Or train the model further with the existing checkpoint as a starting point:

```python
config = TrainConfig(
    model=model,
    dataset=dataset,
    resume_from_checkpoint=checkpoint,
    recipe=recipe,
)
```

Why might you want to continue training the model? As an example, you can implement curriculum learning by increasing the difficulty of the data and reward function over time. The new run starts from the trained weights with an untrained optimizer:

```python
simple_config = TrainConfig(
    model=model,
    dataset=simple_dataset,
    recipe=simple_recipe,
)

with simple_config.launch() as simple_run:
    simple_checkpoint = None
    while True:
        done = simple_run.done()
        latest = simple_run.latest_checkpoint()
        if latest is not None and latest != simple_checkpoint:
            simple_checkpoint = latest
        if done:
            break
        time.sleep(30)

complex_config = TrainConfig(
    model=model,
    dataset=complex_dataset,
    resume_from_checkpoint=simple_checkpoint,
    recipe=complex_recipe,
)

with complex_config.launch() as complex_run:
    complex_checkpoint = None
    while True:
        done = complex_run.done()
        latest = complex_run.latest_checkpoint()
        if latest is not None and latest != complex_checkpoint:
            complex_checkpoint = latest
        if done:
            break
        time.sleep(30)
```
