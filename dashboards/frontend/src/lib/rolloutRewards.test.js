import assert from "node:assert/strict";
import test from "node:test";
import { hasRecordedReward, withReportedRewards } from "./rolloutRewards.js";

const key = "rollout/episode_raw_reward";
const empty = (step) => ({ rollout_id: step, total: 0, episode_count: 0, mean: 0 });

test("metrics-only resumed steps use raw episode rewards, including real zeros", () => {
  const rows = [empty(30), empty(31), empty(199)];
  const result = withReportedRewards(rows, {
    series: { [key]: [[30, 0.7486328125, 100], [31, 0, 200], [199, 0.77861328125, 300]] },
    step_keys: { [key]: "rollout/step" },
  });
  assert.deepEqual(result.map((r) => r.mean), [0.7486328125, 0, 0.77861328125]);
  assert.ok(result.every((r) => r.reward_source === key && hasRecordedReward(r)));
  assert.ok(result.every((r) => r.total === 0 && r.episode_count === 0 && r.reward_stats === null));
  assert.equal(rows[0].mean, 0); // Do not mutate stored summaries.
});

test("sample-derived summaries retain their weighting and percentiles", () => {
  const sampled = { rollout_id: 1, total: 10, episode_count: 4, mean: 0.5, reward_stats: { p50: 0.6 } };
  const [result] = withReportedRewards([sampled], { series: { [key]: [[1, 0.9]] } });
  assert.equal(result, sampled);
});

test("missing raw rewards are unknown, never normalized rewards or fabricated zeros", () => {
  for (const payload of [null, {}, { series: { "rollout/rewards": [[1, -0.01]], "train/loss": [[1, 0.9]] } }]) {
    const [row] = withReportedRewards([empty(1)], payload);
    assert.equal(row.mean, null);
    assert.equal(row.reward_source, null);
    assert.equal(hasRecordedReward(row), false);
  }
});

test("legacy metrics without an axis work, incompatible axes and nonfinite values do not", () => {
  assert.equal(withReportedRewards([empty(1)], { series: { [key]: [[1, 0.8]] } })[0].mean, 0.8);
  for (const axis of ["train/step", "eval/step", "_step"]) {
    const [row] = withReportedRewards([empty(1)], { series: { [key]: [[1, 0.8]] }, step_keys: { [key]: axis } });
    assert.equal(row.mean, null);
  }
  const result = withReportedRewards([empty(1), empty(2), empty(3)], {
    series: { [key]: [[1, NaN], [2, Infinity], [3, "0.8"]] },
  });
  assert.ok(result.every((row) => !hasRecordedReward(row)));
});

test("unreported steps stay unknown instead of interpolating or shifting resumed steps", () => {
  const result = withReportedRewards([empty(29), empty(30), empty(31)], {
    series: { [key]: [[30, 0.8]] },
  });
  assert.deepEqual(result.map((r) => r.mean), [null, 0.8, null]);
});
