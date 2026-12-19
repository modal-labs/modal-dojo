"""Install shared cooperative stopping in Slime/Miles training entrypoints.

This build-time script uses the AST to identify the loop and native save block.
It runs after source overlays, reporting patches, and the budget patch. Two
cleanup layouts are supported: explicit ``dispose`` calls after the loop (slime,
older Miles) and Miles' ``Disposer``, which cleans up after ``train`` returns.
An unknown loop/save/cleanup layout is left unpatched with a build-log warning:
its trainer never registers, so ``set-steps`` reports that the run does not
support dynamic stopping and the launcher does not wait for an acknowledgment.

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
_BUDGET_SCAFFOLDING = {"_md_final = False", "if _md_final:\n    break"}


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


def _save_scopes(body: list[ast.stmt], due: set[str]):
    """Find the save block through timing contexts, preserving their exits.

    ``due`` names variables the loop assigns from the save schedule
    (``scheduled_save_due = should_run_periodic_action(..., args.save_interval, ...)``).
    """
    for node in body:
        if isinstance(node, ast.If) and (
            _contains(node.test, "args.save_interval")
            or any(isinstance(n, ast.Name) and n.id in due for n in ast.walk(node.test))
        ):
            yield body, node
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            yield from _save_scopes(node.body, due)


def _assigns(node: ast.AST, name: str) -> bool:
    return isinstance(node, ast.Assign) and any(
        isinstance(t, ast.Name) and t.id == name for t in node.targets
    )


def _unwrap(body: list[ast.stmt]) -> list[ast.stmt]:
    """The statements inside timing contexts that wrap a whole block.

    The budget patch's ``_md_final`` reset and break sit beside the context.
    """
    while True:
        rest = [n for n in body if ast.unparse(n) not in _BUDGET_SCAFFOLDING]
        if len(rest) != 1 or not isinstance(rest[0], (ast.With, ast.AsyncWith)):
            return body
        body = rest[0].body


def _uses_disposer(train: ast.AsyncFunctionDef | ast.FunctionDef) -> bool:
    """Whether a Disposer owns rollout cleanup once ``train`` returns."""
    if "disposer" not in {a.arg for a in train.args.kwonlyargs}:
        return False
    return any(
        isinstance(n, ast.Call)
        and ast.unparse(n.func) == "disposer.add"
        and any(ast.unparse(a) == "rollout_executor" for a in n.args)
        for n in ast.walk(train)
    )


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
    due = {
        t.id
        for n in _unwrap(loop.body)
        if isinstance(n, ast.Assign) and _contains(n.value, "args.save_interval")
        for t in n.targets
        if isinstance(t, ast.Name)
    }
    saves = list(_save_scopes(loop.body, due))
    if len(saves) != 1:
        raise ValueError("Expected one native checkpoint boundary")
    save_body, save = saves[0]
    # Only integrate entrypoints with a known coordinated cleanup path.
    disposer = _uses_disposer(train)
    cleanup = train.body[train.body.index(loop) + 1 :]
    cleanup_paths = (
        ("rollout_manager.dispose.remote()",),
        (
            "rollout_executor.dispose.remote()",
            "inference_controller.dispose()",
            "actor_model.dispose()",
        ),
    )
    if not disposer and not any(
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
    # The first generation may close a timing context around the setup.
    prefetch_body, prefetch_index = train.body, loop_index - 1
    while prefetch_index >= 0 and isinstance(
        prefetch_body[prefetch_index], (ast.With, ast.AsyncWith)
    ):
        prefetch_body = prefetch_body[prefetch_index].body
        prefetch_index = len(prefetch_body) - 1
    prefetch = prefetch_body[prefetch_index] if prefetch_index >= 0 else None
    has_prefetch = _assigns(prefetch, "rollout_data_next_future")
    if has_prefetch:
        # Do not start speculative work when resuming an already-reached target.
        prefetch.value = ast.IfExp(
            test=ast.parse("_dojo_control.finished", mode="eval").body,
            body=ast.Constant(None),
            orelse=prefetch.value,
        )
    elif any(_contains(n, "rollout_data_next_future") for n in loop.body):
        raise ValueError("Unsupported asynchronous prefetch layout")
    late_generation = None
    if disposer:
        late_generation = _install_disposer_lookahead(loop, has_prefetch)
    if has_prefetch:
        prefetch_body[prefetch_index:prefetch_index] = _statements(init)
    else:
        train.body[loop_index:loop_index] = _statements(init)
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
    if has_prefetch and disposer:
        # Prefetch is gated by the acknowledged target (see
        # _install_disposer_lookahead), so only drain here: starting generation
        # before the save would break the layout's deferrals around saves,
        # weight updates and colocated pauses.
        boundary += (
            "\nif _dojo_control.stopping and rollout_data_next_future is not None:"
            "\n    await rollout_data_next_future\n    rollout_data_next_future = None"
        )
    elif has_prefetch:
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
    if late_generation is not None:
        # An extension acknowledged at the old final step's boundary, after
        # has_next_rollout ruled out prefetch: generate the newly admitted
        # rollout once this step's deferred work is done. A future left from
        # the top of this step has already been consumed.
        body = _unwrap(loop.body)
        tail = len(body)
        if _contains(body[-1], "args.debug_exit_after_rollout"):
            tail -= 1
        body[tail:tail] = _statements(
            "if (not has_next_rollout and rollout_id + 1 < _dojo_control.target_steps"
            " and not _dojo_control.finished and (rollout_data_next_future is None"
            " or rollout_data_next_future is _dojo_consumed)):\n    "
            + ast.unparse(late_generation)
        )
        body[0:0] = _statements("_dojo_consumed = rollout_data_next_future")
    # With a Disposer, rollout cleanup runs after train returns; its failure
    # still fails the trainer process, so the launcher records no success.
    train.body.extend(_statements(call("finish")))
    ast.fix_missing_locations(tree)
    patched = f"# {MARKER}\n" + ast.unparse(tree) + "\n"
    compile(patched, "<training-control>", "exec")
    return patched


def _install_disposer_lookahead(loop: ast.For, has_prefetch: bool) -> ast.Assign | None:
    """Gate a Disposer loop's look-ahead on the acknowledged target.

    Every ``rollout_id + 1 < args.num_rollout`` (prefetch, colocated restart,
    the next rollout's weight sync) reads the current target, and no new
    generation starts once the controller finishes (a Budget stop continues
    its rollout). Returns the prefetch assignment for late extensions, or None
    for the synchronous loop.
    """
    more = ast.parse(
        "rollout_id + 1 < _dojo_control.target_steps and not _dojo_control.finished",
        mode="eval",
    ).body

    class Lookahead(ast.NodeTransformer):
        def visit_Compare(self, node):
            if ast.unparse(node) == "rollout_id + 1 < args.num_rollout":
                return copy.deepcopy(more)
            return self.generic_visit(node)

    Lookahead().visit(loop)
    if not has_prefetch:
        if any(_contains(n, "rollout_data_next_future") for n in loop.body):
            raise ValueError("Unsupported asynchronous prefetch layout")
        return None
    if not any(
        _assigns(n, "has_next_rollout") and ast.unparse(n.value) == ast.unparse(more)
        for n in _unwrap(loop.body)
    ):
        raise ValueError("Unsupported asynchronous prefetch boundary")
    generations = [
        n
        for n in ast.walk(loop)
        if _assigns(n, "rollout_data_next_future")
        and not (isinstance(n.value, ast.Constant) and n.value.value is None)
    ]
    if not generations or any(
        "prepare_and_generate(rollout_id + 1)" not in ast.unparse(n.value)
        for n in generations
    ):
        raise ValueError("Unsupported asynchronous prefetch assignment")
    generation = copy.deepcopy(generations[0])
    for node in generations:
        node.value = ast.IfExp(
            test=ast.parse("_dojo_control.finished", mode="eval").body,
            body=ast.Constant(None),
            orelse=node.value,
        )
    return generation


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
