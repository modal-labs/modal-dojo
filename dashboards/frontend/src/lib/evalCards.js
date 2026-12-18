function finite(value) {
  const n = Number(value);
  return value == null || value === "" || !Number.isFinite(n) ? null : n;
}

// Dashed lines one standard error either side of a card's value.
export const STANDARD_ERROR_LINES = [
  { key: "hi", label: "+1 SE", color: "var(--color-c-gray-40, #747474)", dash: "3 3" },
  { key: "lo", label: "−1 SE", color: "var(--color-c-gray-40, #747474)", dash: "3 3" },
];

// One series per card of a run's Modal Evals records: each step's value, with
// `lo` / `hi` one standard error either side when the card has one. Cards keep
// the order they first appear in; points are sorted by step.
export function evalCardSeries(records) {
  const series = new Map();
  for (const record of Array.isArray(records) ? records : []) {
    const step = finite(record?.step);
    const cards = record?.cards;
    if (step == null || !cards || typeof cards !== "object") continue;
    for (const [name, card] of Object.entries(cards)) {
      const value = finite(card?.value);
      if (value == null) continue;
      const error = finite(card?.standard_error);
      const point = { x: step, y: value };
      if (error != null) Object.assign(point, { lo: value - error, hi: value + error });
      if (!series.has(name)) series.set(name, []);
      series.get(name).push(point);
    }
  }
  return [...series].map(([name, data]) => ({ name, data: data.sort((a, b) => a.x - b.x) }));
}

// `evalCardSeries` on the reward chart's axis: a checkpoint saved after `step`
// steps is the one after rollout `step - 1`, so each point moves there, keeping
// its `step`.
export function evalCardSeriesByRollout(records) {
  return evalCardSeries(records).map(({ name, data }) => ({
    name,
    data: data.map((point) => ({ ...point, x: point.x - 1, step: point.x })),
  }));
}
