"""GPU smoke test: change a live stop target, then resume its checkpoint.

Run from the repository root with MODAL_ENVIRONMENT explicitly selected:
    MODAL_ENVIRONMENT=helena-dev uv run python -m scripts.smoke_dynamic_stopping \
        --framework slime --out /tmp/slime-stop-smoke.json

Each framework uses one H100, short arithmetic rollouts, an eight-step horizon
shortened to four after progress is visible, and one resumed update. The final
JSON records run/app IDs, acknowledgments, and committed checkpoint paths.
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


def configuration(framework: str, name: str, *, load: str = "") -> TrainConfig:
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
        num_rollout=5 if load else 8,
        rollout_batch_size=2,
        n_samples_per_prompt=2,
        global_batch_size=4,
        use_dynamic_batch_size=False,
        rollout_max_response_len=128,
        apply_chat_template_kwargs={"enable_thinking": False},
        rm_type="deepscaler",
        eval_interval=None,
        save_interval=5 if load else 8,
        load=load,
        no_save_optim=False,
        no_load_optim=False,
        max_retries=0,
        extra_config={
            "micro_batch_size": 1,
            "skip_eval_before_train": True,
            **({"use_checkpoint_opt_param_scheduler": True} if load else {}),
        },
    )
    return TrainConfig(model=model_cls(), recipe=recipe, dataset=ArithmeticDataset())


def smoke(framework: str, output: Path, name: str) -> None:
    if os.environ.get("MODAL_ENVIRONMENT") != "helena-dev":
        raise ValueError("This smoke test requires MODAL_ENVIRONMENT=helena-dev.")
    evidence = {
        "framework": framework,
        "environment": "helena-dev",
        "name": name,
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
                                "4",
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
            assert checkpoint.name == ("iter_0000003" if stop else "iter_0000004"), (
                checkpoint
            )
            state = entry["control"]["observed"]
            assert state["completed_steps"] == (4 if stop else 5), state
            if stop:
                assert request is not None
                assert state["request"]["request_id"] == request["request_id"]
                assert state["original_steps"] == 8
                assert fresh.metadata["terminal_reason"] == "requested_stop_step"
            else:
                # Explicit recipe.load resumes native optimizer/iteration state;
                # Dojo's resumed_from_checkpoint flag tracks automatic retries.
                assert entry["initial_control"]["completed_steps"] == 4, entry
            return fresh.checkpoint_dir
        except Exception as exc:
            entry["error"] = str(exc)
            raise
        finally:
            run.close()
            entry["app_stop_requested"] = True
            record()

    load = run_stage(configuration(framework, name), stop=True)
    run_stage(configuration(framework, name, load=load), stop=False)
    evidence["passed"] = True
    record()
    print(f"SMOKE PASSED: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--framework", choices=["slime", "miles"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate configuration and rows without launching GPUs.",
    )
    args = parser.parse_args()
    name = args.name or f"dynamic-stop-{args.framework}-{int(time.time())}"
    if args.check:
        config = configuration(args.framework, name)
        assert len(list(config.dataset.rows())) == 64
        assert config.recipe.num_rollout == 8
        print(f"Preflight passed: {args.framework}, {config.model.model_name}, H100:1")
    else:
        smoke(args.framework, args.out, name)


if __name__ == "__main__":
    main()
