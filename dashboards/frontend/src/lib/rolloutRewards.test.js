import assert from "node:assert/strict";
import test from "node:test";
import { distributionEndpoints, hasRecordedReward } from "./rolloutRewards.js";
import { fetchRunAdvantages, fetchRunRollouts } from "./api.js";

test("unknown rewards stay unknown and actual zero rewards remain visible", async (t) => {
  t.mock.method(globalThis, "fetch", async () => new Response(JSON.stringify([
    { rollout_id: 30, total: 0, mean: null },
    { rollout_id: 31, total: 0, mean: 0, reward_source: "rollout/episode_raw_reward" },
    { rollout_id: 32, total: 4, mean: 0.8, reward_stats: { p50: 0.9 } },
  ])));
  const rows = await fetchRunRollouts("example");
  assert.deepEqual(rows.map(r => r.mean), [null, 0, 0.8]);
  assert.deepEqual(rows.map(hasRecordedReward), [false, true, true]);
  assert.equal(rows[1].reward_source, "rollout/episode_raw_reward");
  assert.deepEqual(rows[2].reward_stats, { p50: 0.9 });
});

test("failed summary reads reject instead of clearing the caller's last good rows", async (t) => {
  t.mock.method(globalThis, "fetch", async () => new Response(
    JSON.stringify({ detail: "Rollout reward metrics unavailable" }), { status: 503 },
  ));
  for (const fetchRows of [fetchRunRollouts, fetchRunAdvantages]) {
    await assert.rejects(fetchRows("example"), /HTTP 503: Rollout reward metrics unavailable/);
  }
});

test("advantage endpoints do not depend on uploaded conversation samples", () => {
  const summaries = [{ rollout_id: 30, total: 0 }, { rollout_id: 199, total: 0 }];
  const advantages = [{ rollout_id: 199 }, { rollout_id: 30 }, { rollout_id: 31 }];
  assert.deepEqual(distributionEndpoints(summaries.filter(r => r.total > 0)), [null, null]);
  assert.deepEqual(distributionEndpoints(advantages), [30, 199]);
  summaries[0].total = 128;
  assert.deepEqual(distributionEndpoints(summaries.filter(r => r.total > 0)), [30, 30]);
  assert.deepEqual(distributionEndpoints(advantages), [30, 199]);
});
