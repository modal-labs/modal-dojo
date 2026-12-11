// A metrics-only rollout has no sample-derived reward (legacy summaries use 0).
// Only raw episode rewards share the summary's per-conversation meaning;
// `rollout/rewards` can be centered/normalized training targets.
export function withReportedRewards(summaries, payload) {
  const key = "rollout/episode_raw_reward";
  const axis = payload?.step_keys?.[key];
  const points = axis == null || axis === "rollout/step"
    ? payload?.series?.[key] ?? []
    : [];
  const byStep = new Map(points.filter(([step, value]) =>
    Number.isInteger(step) && Number.isFinite(value)));
  return summaries.map((row) => {
    if (row.total > 0) return row;
    const mean = byStep.get(row.rollout_id) ?? null;
    return { ...row, mean, reward_stats: null, reward_source: mean === null ? null : key };
  });
}

export function hasRecordedReward(row) {
  return typeof row.mean === "number" && Number.isFinite(row.mean);
}
