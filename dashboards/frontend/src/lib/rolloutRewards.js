export function hasRecordedReward(row) {
  return typeof row.mean === "number" && Number.isFinite(row.mean);
}

// Score and advantage distributions have independent availability.
export function distributionEndpoints(rows) {
  if (!rows.length) return [null, null];
  let first = Infinity;
  let last = -Infinity;
  for (const row of rows) {
    first = Math.min(first, row.rollout_id);
    last = Math.max(last, row.rollout_id);
  }
  return [first, last];
}
