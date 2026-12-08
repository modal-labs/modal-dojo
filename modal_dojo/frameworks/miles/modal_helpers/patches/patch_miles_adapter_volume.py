"""Publish Miles adapter checkpoints written on separate node-local Volume mounts."""

from pathlib import Path

ROOT = Path("/root/miles/miles")
MARKER = "PATCHED_MODAL_DOJO_ADAPTER_VOLUME"


def replace(path: Path, old: str, new: str) -> None:
    source = path.read_text()
    if MARKER in source:
        return
    if source.count(old) != 1:
        raise RuntimeError(f"Adapter checkpoint layout changed in {path}")
    source = source.replace(old, new)
    compile(source, str(path), "exec")
    path.write_text(source)


def main() -> None:
    adapter = ROOT / "backends/training_utils/checkpoint/adapter"
    # Rank 0 broadcasts a unique physical directory name. Other nodes must
    # create it on their local mounts before their writers start.
    replace(
        adapter / "commit.py",
        "        yield UncommittedAdapterDir(path, commit_id)",
        f"""        # {MARKER}
        from .adapter_state import agree_on_failure_context
        with agree_on_failure_context():
            path.mkdir(parents=True, exist_ok=True)
        yield UncommittedAdapterDir(path, commit_id)""",
    )
    # All ranks reach this return after the optional PEFT export. The Dojo
    # helper publishes shard writers first and the coordinator's symlink last.
    replace(
        adapter / "adapter_dir.py",
        "    return CommittedAdapterDir(written.path, written.commit_id)",
        f"""    # {MARKER}
    from modal_dojo.common.torch_dist_checkpoint import commit_latest_checkpoint_volume
    commit_latest_checkpoint_volume()
    return CommittedAdapterDir(written.path, written.commit_id)""",
    )
    # For raw LoRA --load points to the frozen base. The rollout checkpoint
    # sits beside the adapter's iteration directory in the training run.
    replace(
        ROOT / "ray/placement_group.py",
        "        await rollout_executor.load(args.start_rollout_id - 1, load=args.load)",
        f"""        # {MARKER}
        from pathlib import Path
        rollout_load = args.load
        if args.megatron_to_hf_mode == "raw" and args.lora_adapter_path:
            adapter = Path(args.lora_adapter_path)
            if adapter.name == "adapter" and adapter.parent.name.startswith("iter_"):
                rollout_load = str(adapter.parent.parent)
        await rollout_executor.load(args.start_rollout_id - 1, load=rollout_load)""",
    )


if __name__ == "__main__":
    main()
