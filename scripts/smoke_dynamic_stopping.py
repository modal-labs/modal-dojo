"""GPU smoke test: change a live stop target, then resume its checkpoint.

Run from the repository root with MODAL_ENVIRONMENT explicitly selected:
    MODAL_ENVIRONMENT=helena-dev uv run python -m scripts.smoke_dynamic_stopping \
        --framework slime --out /tmp/slime-stop-smoke.json

Each framework uses one H100, short arithmetic rollouts, an eight-step horizon
shortened to four after progress is visible, and one resumed update. The final
JSON records run/app IDs, acknowledgments, and committed checkpoint paths.
With --extend, grow a four-step run to six, inspect its saved LR schedules,
then resume for one update using the saved optimizer and scheduler state.
Miles metadata inspection briefly uses an L4 for its CUDA-dependent imports;
Slime metadata inspection uses a CPU container.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

from modal_dojo import DatasetConfig, TrainConfig, TrainingRun
from modal_dojo.common.models import Qwen3_0_6B, Qwen3_5_4B
from modal_dojo.train_recipes.slime_recipe import Qwen3_0_6B_Recipe
from modal_dojo.train_recipes.miles_recipe import Qwen3_5_4B_Miles_Recipe


class ArithmeticDataset(DatasetConfig):
    def input_key(self):
        return "messages"

    def label_key(self):
        return "label"

    def cache_key(self):
        return "dynamic-stopping-arithmetic-v1"

    def rows(self):
        for i in range(64):
            a, b = i % 10 + 1, i % 7 + 1
            yield {
                "messages": [
                    {
                        "role": "user",
                        "content": f"What is {a} + {b}? Give only the answer in \\boxed{{}}.",
                    }
                ],
                "label": str(a + b),
            }


def configuration(
    framework: str, name: str, *, load: str = "", extend: bool = False
) -> TrainConfig:
    recipe_cls, model_cls = (
        (Qwen3_0_6B_Recipe, Qwen3_0_6B)
        if framework == "slime"
        else (Qwen3_5_4B_Miles_Recipe, Qwen3_5_4B)
    )
    recipe = recipe_cls(
        name=name,
        gpu_type="H100",
        actor_num_nodes=1,
        actor_num_gpus_per_node=1,
        colocate=True,
        num_rollout=(7 if load else 4) if extend else (5 if load else 8),
        rollout_batch_size=2,
        n_samples_per_prompt=2,
        global_batch_size=4,
        use_dynamic_batch_size=False,
        rollout_max_response_len=128,
        apply_chat_template_kwargs={"enable_thinking": False},
        rm_type="deepscaler",
        eval_interval=None,
        save_interval=(7 if load else 4) if extend else (5 if load else 8),
        lr=1e-6,
        lr_decay_style="linear" if extend else "constant",
        load=load,
        no_save_optim=False,
        no_load_optim=False,
        max_retries=0,
        extra_config={
            "micro_batch_size": 1,
            "skip_eval_before_train": True,
            **({"min_lr": 1e-7} if extend else {}),
            **({"use_checkpoint_opt_param_scheduler": True} if load else {}),
        },
    )
    return TrainConfig(model=model_cls(), recipe=recipe, dataset=ArithmeticDataset())


def read_checkpoint_schedules(paths: list[str]) -> list[dict]:
    """Read common metadata without loading model or optimizer tensors."""
    from pathlib import Path

    import torch
    from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler

    results = []
    for path in paths:
        common = Path(path) / "common.pt"
        if common.exists():
            saved = torch.load(common, map_location="cpu", weights_only=False)
        else:
            from torch.distributed.checkpoint import (
                DefaultLoadPlanner,
                FileSystemReader,
                load_state_dict,
            )

            reader = FileSystemReader(path)
            keys = [
                key
                for key in reader.read_metadata().state_dict_metadata
                if key.startswith("common_state/")
            ]
            assert len(keys) == 1, f"Unexpected common checkpoint state: {keys}"
            # Load only the common metadata, not the model/optimizer tensors.
            packed = {keys[0]: None}
            load_state_dict(
                packed,
                reader,
                no_dist=True,
                planner=DefaultLoadPlanner(
                    flatten_state_dict=False, flatten_sharded_tensors=False
                ),
            )
            saved = packed[keys[0]]
            if isinstance(saved, list) and len(saved) == 1:
                saved = saved[0]
        state = saved["opt_param_scheduler"]
        scheduler = OptimizerParamScheduler.__new__(OptimizerParamScheduler)
        scheduler.__dict__.update(state)
        scheduler.init_lr = 0.0
        results.append(
            {
                "path": path,
                "num_rollout": saved["args"].num_rollout,
                "train_iters": saved["args"].train_iters,
                "scheduler": state,
                "learning_rate": scheduler.get_lr({}),
            }
        )
    return results


def inspect_schedules(
    framework: str, checkpoint: dict, *, resumed: bool = False
) -> list[dict]:
    import modal
    from modal_dojo.frameworks.slime.launcher import SLIME_IMAGE

    registry = (
        SLIME_IMAGE if framework == "slime" else Qwen3_5_4B_Miles_Recipe().docker_image
    )
    app = modal.App(f"dynamic-extension-{framework}-checkpoint-inspection")
    inspect = app.function(
        image=modal.Image.from_registry(registry)
        .entrypoint([])
        .env({"PYTHONPATH": f"/root/{framework}:/root/Megatron-LM"}),
        # Miles' native checkpoint objects import CUDA-dependent libraries.
        gpu="L4" if framework == "miles" else None,
        volumes={
            "/checkpoints": modal.Volume.from_name(
                checkpoint["checkpoints_volume_name"]
            )
        },
        serialized=True,
        memory=4096,
        timeout=300,
    )(read_checkpoint_schedules)
    root = str(Path(checkpoint["path"]).parent)
    iterations = [6] if resumed else [3, 5]
    with modal.enable_output(), app.run():
        results = inspect.remote([f"{root}/iter_{i:07d}" for i in iterations])
    for result, iteration in zip(results, iterations, strict=True):
        state = result["scheduler"]
        assert (
            result["num_rollout"] == result["train_iters"] == (7 if resumed else 4)
        ), result
        assert state["lr_decay_steps"] == state["wd_incr_steps"] == 16, result
        assert state["num_steps"] == (iteration + 1) * 4, result
        assert state["lr_decay_style"] == "linear", result
        assert state["max_lr"] == 1e-6 and state["min_lr"] == 1e-7, result
        assert abs(result["learning_rate"] - 1e-7) < 1e-12, result
    if not resumed:
        assert {
            k: v for k, v in results[0]["scheduler"].items() if k != "num_steps"
        } == {k: v for k, v in results[1]["scheduler"].items() if k != "num_steps"}
    return results


def smoke(
    framework: str, output: Path, name: str, *, extend: bool = False, load: str = ""
) -> None:
    if os.environ.get("MODAL_ENVIRONMENT") != "helena-dev":
        raise ValueError("This smoke test requires MODAL_ENVIRONMENT=helena-dev.")
    evidence = {
        "framework": framework,
        "environment": "helena-dev",
        "name": name,
        "mode": "extend" if extend else "shorten",
        "runs": [],
    }

    def record():
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(evidence, indent=2, default=str) + "\n")

    def run_stage(config: TrainConfig, *, stop: bool):
        run = config.launch()
        entry = {
            "run_id": run.training_run_id,
            "app_id": run.modal_app_id,
            "stage": "stop" if stop else "resume",
        }
        evidence["runs"].append(entry)
        record()
        deadline = time.monotonic() + 2400
        last_log = 0
        request = None
        try:
            while not run.done():
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Timed out waiting for {run.training_run_id}")
                fresh = TrainingRun.from_id(run.training_run_id)
                progress = (fresh.metadata or {}).get("framework_progress", {})
                current = progress.get("current", 0)
                status = fresh.control_status()
                if status.observed is not None and "initial_control" not in entry:
                    entry["initial_control"] = status.observed.model_dump(mode="json")
                    record()
                if stop and request is None and current >= 2:
                    if (
                        status.observed is not None
                        and status.observed.phase == "running"
                    ):
                        # Exercise the CLI as a real client of the live shared API.
                        import subprocess
                        import sys

                        receipt = subprocess.run(
                            [
                                sys.executable,
                                "-m",
                                "modal_dojo.cli",
                                "run",
                                "stop",
                                run.training_run_id,
                                "--at-step",
                                "6" if extend else "4",
                                "--json",
                            ],
                            capture_output=True,
                            text=True,
                        )
                        if receipt.returncode:
                            raise RuntimeError(receipt.stderr or receipt.stdout)
                        request = json.loads(receipt.stdout)
                        entry["request"] = request
                        entry["requested_during_step"] = current
                        record()
                        print(f"STOP REQUEST: {json.dumps(request)}", flush=True)
                if time.monotonic() - last_log >= 30:
                    print(
                        f"PROGRESS {run.training_run_id}: {fresh.status.value} {progress}",
                        flush=True,
                    )
                    last_log = time.monotonic()
                time.sleep(2)
            run.wait()
            fresh = TrainingRun.from_id(run.training_run_id)
            entry["status"] = fresh.status.value
            entry["control"] = fresh.control_status().model_dump(mode="json")
            entry["metadata"] = fresh.metadata
            checkpoint = fresh.latest_checkpoint()
            entry["checkpoint"] = asdict(checkpoint) if checkpoint else None
            record()
            expected = "stopped" if stop else "completed"
            assert fresh.status.value == expected, (fresh.status, fresh.error_message)
            assert checkpoint is not None, "No complete committed checkpoint"
            target = (6 if extend else 4) if stop else (7 if extend else 5)
            assert checkpoint.name == f"iter_{target - 1:07d}", checkpoint
            state = entry["control"]["observed"]
            assert state["completed_steps"] == target, state
            if stop:
                assert request is not None
                assert state["request"]["request_id"] == request["request_id"]
                assert state["original_steps"] == (4 if extend else 8)
                assert fresh.metadata["terminal_reason"] == "requested_stop_step"
            else:
                # Explicit recipe.load resumes native optimizer/iteration state;
                # Dojo's resumed_from_checkpoint flag tracks automatic retries.
                assert entry["initial_control"]["completed_steps"] == (
                    6 if extend else 4
                ), entry
            return fresh.checkpoint_dir
        except Exception as exc:
            entry["error"] = str(exc)
            raise
        finally:
            run.close()
            entry["app_stop_requested"] = True
            record()

    if not load:
        load = run_stage(configuration(framework, name, extend=extend), stop=True)
        if extend:
            evidence["checkpoint_schedules"] = inspect_schedules(
                framework, evidence["runs"][0]["checkpoint"]
            )
    run_stage(configuration(framework, name, load=load, extend=extend), stop=False)
    if extend:
        evidence["resumed_checkpoint_schedule"] = inspect_schedules(
            framework, evidence["runs"][-1]["checkpoint"], resumed=True
        )
    evidence["passed"] = True
    record()
    print(f"SMOKE PASSED: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--framework", choices=["slime", "miles"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name")
    parser.add_argument("--extend", action="store_true")
    parser.add_argument(
        "--load", default="", help="Verify only continuation from this checkpoint."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate configuration and rows without launching GPUs.",
    )
    args = parser.parse_args()
    name = args.name or f"dynamic-stop-{args.framework}-{int(time.time())}"
    if args.check:
        config = configuration(args.framework, name, extend=args.extend, load=args.load)
        assert len(list(config.dataset.rows())) == 64
        expected = (7 if args.load else 4) if args.extend else (5 if args.load else 8)
        assert config.recipe.num_rollout == expected
        print(f"Preflight passed: {args.framework}, {config.model.model_name}, H100:1")
    else:
        smoke(args.framework, args.out, name, extend=args.extend, load=args.load)


if __name__ == "__main__":
    main()
