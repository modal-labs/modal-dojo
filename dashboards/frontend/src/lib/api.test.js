import assert from "node:assert/strict";
import test from "node:test";
import { fetchRunAdvantages, fetchRunRollouts } from "./api.js";

test("unknown rewards stay unknown and actual zero rewards remain visible", async (t) => {
  t.mock.method(globalThis, "fetch", async () => new Response(JSON.stringify([
    { rollout_id: 30, total: 0, mean: null },
    { rollout_id: 31, total: 0, mean: 0, reward_source: "rollout/episode_raw_reward" },
    { rollout_id: 32, total: 4, mean: 0.8, reward_stats: { p50: 0.9 } },
  ])));
  const rows = await fetchRunRollouts("example");
  assert.deepEqual(rows.map(r => r.mean), [null, 0, 0.8]);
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

test("advantage rows are sorted independently of conversation sample availability", async (t) => {
  t.mock.method(globalThis, "fetch", async () => new Response(JSON.stringify([
    { rollout_id: 199, stats: { mean: 0.1 } },
    { rollout_id: 30, stats: { mean: -0.1 } },
    { rollout_id: 31, stats: { mean: 0 } },
  ])));
  const rows = await fetchRunAdvantages("example");
  assert.deepEqual(rows.map(r => r.rollout_id), [30, 31, 199]);
  assert.deepEqual(rows.map(r => r.stats.mean), [-0.1, 0, 0.1]);
});
