// Progress comes from an explicit completed-step count, not a metric log index.
export function readFrameworkProgress(run) {
  const p = run?.framework_progress;
  if (p?.current == null) return null;
  const current = Number(p.current);
  if (!Number.isFinite(current) || current < 0) return null;
  const total = p.total == null ? null : Number(p.total);
  const knownTotal = Number.isFinite(total) && total > 0 ? total : null;
  return {
    current: knownTotal == null ? current : Math.min(current, knownTotal),
    total: knownTotal,
    unit: p.unit || "step",
  };
}

export function progressLabel(progress) {
  if (!progress) return "";
  const unit = String(progress.unit || "step");
  const label = unit.charAt(0).toUpperCase() + unit.slice(1);
  return `${label} ${progress.current}${progress.total == null ? "" : ` / ${progress.total}`}`;
}
