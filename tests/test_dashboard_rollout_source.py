"""External conversations use the existing authenticated rollout endpoints."""

import json

import pytest
from click.testing import CliRunner

from modal_dojo import _dashboard
from modal_dojo.cli.builtin import setup_command
from modal_dojo.common import config
from modal_dojo.common.dashboard_rollouts import load_rollout_source
from modal_dojo.utils.metadata import MetadataStore
from tests.test_dashboard_metrics import AUTH, RUN_ID, _batch, _client, _save_run


class Source:
    calls = 0
    error = False
    wrong_run = False
    missing = False

    async def enrich_summaries(self, run, summaries, metrics):
        assert metrics[7]["rollout/episode_raw_reward"] == 0.75
        summaries[0].total = summaries[0].episode_count = 2
        return summaries

    async def get_rollout(self, run, rollout_id):
        self.calls += 1
        if self.error:
            raise OSError("temporarily incomplete")
        if self.missing:
            return None
        return {
            "training_run_id": "wrong" if self.wrong_run else run.training_run_id,
            "rollout_id": rollout_id,
            "samples": [
                {
                    "score": 0.75,
                    "metadata": {
                        "trajectory_messages": [
                            {"role": "assistant", "content": "complete conversation"}
                        ]
                    },
                }
            ],
        }


def _stored(fake_volume, samples):
    fake_volume.files[
        f"{MetadataStore.TRAINING_ROLLOUTS.value}/{RUN_ID}__00000007.json"
    ] = json.dumps(
        {
            "training_run_id": RUN_ID,
            "rollout_id": 7,
            "created_at": 100,
            "samples": samples,
            "metrics": {},
        }
    ).encode()


def test_metrics_only_rollout_uses_source_for_counts_and_full_messages(
    fake_volume, monkeypatch, tmp_path
):
    _save_run()
    source = Source()
    monkeypatch.setattr(_dashboard, "load_rollout_source", lambda _: source)
    _stored(fake_volume, [])
    with _client(monkeypatch, tmp_path) as client:
        client.post(
            "/api/metric-points",
            json=_batch([(7, {"rollout/episode_raw_reward": 0.75})]),
            headers=AUTH,
        )
        listed = client.get(f"/api/runs/{RUN_ID}/rollouts")
        assert listed.status_code == 200
        assert listed.json()[0]["total"] == 2
        assert listed.json()[0]["mean"] == 0.75
        detail = client.get(f"/api/runs/{RUN_ID}/rollouts/7")
        assert detail.status_code == 200
        assert (
            detail.json()["samples"][0]["metadata"]["trajectory_messages"][0]["content"]
            == "complete conversation"
        )
        assert source.calls == 1
        source.error = True
        assert client.get(f"/api/runs/{RUN_ID}/rollouts/7").status_code == 503
        source.error = False
        assert client.get(f"/api/runs/{RUN_ID}/rollouts/7").status_code == 200
    # Reads never backfill full conversations into metadata.
    stored = json.loads(
        fake_volume.files[
            f"{MetadataStore.TRAINING_ROLLOUTS.value}/{RUN_ID}__00000007.json"
        ]
    )
    assert stored["samples"] == []


def test_existing_samples_take_precedence(fake_volume, monkeypatch, tmp_path):
    _save_run()
    source = Source()
    monkeypatch.setattr(_dashboard, "load_rollout_source", lambda _: source)
    _stored(fake_volume, [{"score": 0.5}])
    with _client(monkeypatch, tmp_path) as client:
        response = client.get(f"/api/runs/{RUN_ID}/rollouts/7")
        assert response.status_code == 200
        assert response.json()["samples"][0]["score"] == 0.5
        assert source.calls == 0


def test_missing_and_wrong_source_results(fake_volume, monkeypatch, tmp_path):
    _save_run()
    source = Source()
    monkeypatch.setattr(_dashboard, "load_rollout_source", lambda _: source)
    with _client(monkeypatch, tmp_path) as client:
        source.wrong_run = True
        assert client.get(f"/api/runs/{RUN_ID}/rollouts/7").status_code == 503
        source.missing = True
        assert client.get(f"/api/runs/{RUN_ID}/rollouts/7").status_code == 404
        assert client.get("/api/runs/unknown/rollouts/7").status_code == 404


def test_source_file_contract(tmp_path):
    assert load_rollout_source(None) is None
    path = tmp_path / "source.py"
    path.write_text("def create_rollout_source(): return object()")
    with pytest.raises(ValueError, match="async enrich_summaries"):
        load_rollout_source(path)
    path.write_text("""
from dataclasses import dataclass
@dataclass
class Source:
    async def enrich_summaries(self, run, summaries, metrics): return summaries
    async def get_rollout(self, run, rollout_id): return None
def create_rollout_source(): return Source()
""")
    assert load_rollout_source(path) is not None


def test_saved_source_can_be_disabled(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.setattr(config, "_dashboard_rollout_source_set", False)
    monkeypatch.setattr(config, "_dashboard_rollout_source", None)
    config.save_dashboard_rollout_source("/saved/source.py")
    assert config.get_dashboard_rollout_source() == "/saved/source.py"
    config.set_dashboard_rollout_source(None)
    assert config.get_dashboard_rollout_source() is None
    config.save_dashboard_rollout_source(None)
    assert "rollout_source" not in config.load_config()["dashboard"]


def test_cli_passes_source_and_rejects_conflicting_flags(monkeypatch, tmp_path):
    from modal_dojo.cli import setup as setup_module

    calls = []
    monkeypatch.setattr(setup_module, "setup", lambda **kw: calls.append(kw))
    source = tmp_path / "source.py"
    source.write_text("# installed by the operator")
    runner = CliRunner()
    assert (
        runner.invoke(setup_command, ["--rollout-source", str(source)]).exit_code == 0
    )
    assert calls[-1]["rollout_source"] == source
    assert runner.invoke(setup_command, ["--no-rollout-source"]).exit_code == 0
    assert calls[-1]["reset_rollout_source"] is True
    assert (
        runner.invoke(
            setup_command, ["--rollout-source", str(source), "--no-rollout-source"]
        ).exit_code
        != 0
    )
