"""Install shared cooperative stopping in Slime/Miles training entrypoints.

This build-time script uses the AST to identify the loop and native save block.
It runs after source overlays, reporting patches, and the budget patch. An
unknown loop/save/cleanup layout (for example Miles' Disposer-based entrypoints)
is left unpatched with a build-log warning: its trainer never registers, so
``set-steps`` reports that the run does not support dynamic stopping and the
launcher does not wait for an acknowledgment.

With a Budget, the budget patch's per-rollout decision is passed to the
controller, so one controller decides every early stop: a spent Budget starts no
speculative generation, drains any in flight, and is acknowledged as a budget
stop rather than as the completion of a pending target.
"""

from __future__ import annotations

import ast
import copy
from pathlib import Path
import sys

MARKER = "PATCHED_MODAL_DOJO_TRAINING_CONTROL_V2"
# budget_stop_patch.MARKER; this script runs standalone, without modal_dojo.
BUDGET_MARKER = "PATCHED_MODAL_DOJO_BUDGET_STOP"
BUDGET_DECISION = "_md_final = _md_budget_final(args, rollout_id)"


def _statements(source: str) -> list[ast.stmt]:
    # Wrapping permits await/break in snippets; the final module is compiled.
    return (
        ast.parse(
            "async def _snippet():\n"
            + "\n".join("    " + s for s in source.splitlines())
        )
        .body[0]
        .body
    )


def _contains(node: ast.AST, expression: str) -> bool:
    expected = ast.dump(ast.parse(expression, mode="eval").body)
    return any(ast.dump(child) == expected for child in ast.walk(node))


def _save_scopes(body: list[ast.stmt]):
    """Find the save block through timing contexts, preserving their exits."""
    for node in body:
        if isinstance(node, ast.If) and _contains(node.test, "args.save_interval"):
            yield body, node
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            yield from _save_scopes(node.body)


def patch_source(source: str) -> str:
    if MARKER in source:
        return source
    if "PATCHED_MODAL_DOJO_TRAINING_CONTROL_V1" in source:
        raise ValueError(
            "Rebuild from unpatched framework source to enable lengthening"
        )
    tree = ast.parse(source)
    functions = [
        n
        for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "train"
    ]
    if len(functions) != 1:
        raise ValueError("Expected one train(args) entrypoint")
    train = functions[0]
    asynchronous = isinstance(train, ast.AsyncFunctionDef)
    loops = [
        n
        for n in train.body
        if isinstance(n, ast.For)
        and ast.unparse(n.target) == "rollout_id"
        and ast.unparse(n.iter) == "range(args.start_rollout_id, args.num_rollout)"
    ]
    if len(loops) != 1:
        raise ValueError("Unsupported training loop: expected the bounded rollout loop")
    loop = loops[0]
    saves = list(_save_scopes(loop.body))
    if len(saves) != 1:
        raise ValueError("Expected one native checkpoint boundary")
    save_body, save = saves[0]
    # Only integrate entrypoints with the known coordinated cleanup path.
    cleanup = train.body[train.body.index(loop) + 1 :]
    cleanup_paths = (
        ("rollout_manager.dispose.remote()",),
        (
            "rollout_executor.dispose.remote()",
            "inference_controller.dispose()",
            "actor_model.dispose()",
        ),
    )
    if not any(
        all(any(_contains(n, call) for n in cleanup) for call in path)
        for path in cleanup_paths
    ):
        raise ValueError(
            "Unsupported rollout cleanup; dynamic stopping cannot be installed safely"
        )

    def call(method: str, args: str = "") -> str:
        return (
            f"await _dojo_control.{method}_async({args})"
            if asynchronous
            else f"_dojo_control.{method}({args})"
        )

    init = (
        "import sys as _dojo_sys\n"
        "if '/root' not in _dojo_sys.path:\n    _dojo_sys.path.insert(0, '/root')\n"
        "from modal_dojo.common.run_control import TrainingController as _DojoController\n"
        + (
            "_dojo_control = await _DojoController.create_async(args)"
            if asynchronous
            else "_dojo_control = _DojoController(args)"
        )
    )
    loop_index = train.body.index(loop)
    prefetch = train.body[loop_index - 1] if loop_index else None
    has_prefetch = isinstance(prefetch, ast.Assign) and any(
        isinstance(target, ast.Name) and target.id == "rollout_data_next_future"
        for target in prefetch.targets
    )
    if has_prefetch:
        # Do not start speculative work when resuming an already-reached target.
        prefetch.value = ast.IfExp(
            test=ast.parse("_dojo_control.finished", mode="eval").body,
            body=ast.Constant(None),
            orelse=prefetch.value,
        )
    elif any(_contains(n, "rollout_data_next_future") for n in loop.body):
        raise ValueError("Unsupported asynchronous prefetch layout")
    insertion = loop_index - int(has_prefetch)
    train.body[insertion:insertion] = _statements(init)
    loop.iter = ast.parse(
        "_dojo_control.iterations(args.start_rollout_id)", mode="eval"
    ).body

    # Force the existing save path, including critic/data state and volume commits.
    # Actor-critic loops save the actor only once it trains (after
    # num_critic_only_steps); the controller's min_steps keeps requested stops
    # past that point, so a requested stop always saves the actor.
    save.test = ast.BoolOp(
        op=ast.Or(),
        values=[ast.parse("_dojo_control.stopping", mode="eval").body, save.test],
    )
    force_count = 0
    for node in ast.walk(save):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "force_sync" for t in node.targets
        ):
            node.value = ast.BoolOp(
                op=ast.Or(),
                values=[
                    ast.parse("_dojo_control.stopping", mode="eval").body,
                    node.value,
                ],
            )
            force_count += 1
        elif isinstance(node, ast.keyword) and node.arg == "force_sync":
            node.value = ast.BoolOp(
                op=ast.Or(),
                values=[
                    ast.parse("_dojo_control.stopping", mode="eval").body,
                    node.value,
                ],
            )
            force_count += 1
    if force_count == 0:
        raise ValueError("Native checkpoint path has no force_sync support")

    budget = BUDGET_MARKER in source
    if budget:
        decisions = [
            node
            for node in save_body[: save_body.index(save)]
            if ast.unparse(node) == BUDGET_DECISION
        ]
        if len(decisions) != 1:
            raise ValueError(
                "Budget decision must precede the native checkpoint boundary"
            )
    boundary = call(
        "check", "rollout_id + 1" + (", budget_final=_md_final" if budget else "")
    )
    if has_prefetch:
        next_rollouts = [
            node
            for node in ast.walk(loop)
            if isinstance(node, ast.If)
            and ast.unparse(node.test) == "rollout_id + 1 < args.num_rollout"
        ]
        if len(next_rollouts) != 1:
            raise ValueError("Unsupported asynchronous prefetch boundary")
        next_rollout = next_rollouts[0]
        if (
            len(next_rollout.body) != 1
            or next_rollout.orelse
            or not isinstance(next_rollout.body[0], ast.Assign)
            or ast.unparse(next_rollout.body[0].targets[0])
            != "rollout_data_next_future"
        ):
            raise ValueError("Unsupported asynchronous prefetch assignment")
        generation = copy.deepcopy(next_rollout.body[0])
        next_rollout.test = ast.parse(
            "rollout_id + 1 < _dojo_control.target_steps", mode="eval"
        ).body
        # Clear the consumed future when the old endpoint prevented prefetch.
        next_rollout.orelse = _statements("rollout_data_next_future = None")
        # An extension can arrive during the old last update, after prefetch was
        # skipped. Generate the newly admitted batch before native weight sync.
        boundary += (
            "\nif not _dojo_control.finished and rollout_data_next_future is None:\n    "
            + ast.unparse(generation)
        )
        # Drain speculative generation before saving rollout data state or disposal.
        wait = (
            "await rollout_data_next_future"
            if asynchronous
            else "ray.get(rollout_data_next_future)"
        )
        boundary += f"\nif _dojo_control.stopping and rollout_data_next_future is not None:\n    {wait}\n    rollout_data_next_future = None"
    save_index = save_body.index(save)
    save_body[save_index:save_index] = _statements(boundary)
    save_index = save_body.index(save)
    # A requested stop skips the rest of the rollout. A Budget stop keeps its
    # weight sync and final eval; the controller then ends the loop.
    save_body[save_index + 1 : save_index + 1] = _statements(
        "if _dojo_control.stopping:\n    "
        + call("checkpoint_saved")
        + "\n    if _dojo_control.exit_after_save:\n        break"
    )
    train.body.extend(_statements(call("finish")))
    ast.fix_missing_locations(tree)
    patched = f"# {MARKER}\n" + ast.unparse(tree) + "\n"
    compile(patched, "<training-control>", "exec")
    return patched


def patch_file(path: Path) -> bool:
    """Patch ``path`` in place; leave an unsupported entrypoint untouched."""
    try:
        patched = patch_source(path.read_text())
    except ValueError as exc:
        print(
            f"WARNING: dynamic stopping is unavailable for {path}: {exc}. "
            "Training runs normally; set-steps will reject this run.",
            flush=True,
        )
        return False
    path.write_text(patched)
    return True


if __name__ == "__main__":
    patch_file(Path(sys.argv[1]))
