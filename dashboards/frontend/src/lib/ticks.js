// "Nice" axis ticks: multiples of 1, 2 or 5 × 10^k that fall inside
// `[min, max]`, roughly `count` of them.
export function niceTicks(min, max, count = 4) {
  if (!Number.isFinite(min) || !Number.isFinite(max) || !(max > min) || count < 1) return [];
  const rough = (max - min) / count;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 5, 10].map((m) => m * power).find((s) => s >= rough);
  if (!Number.isFinite(step) || step <= 0) return [min, max];
  const out = [];
  for (let v = Math.ceil(min / step) * step; v <= max + step / 1e6; v += step) {
    // Fixed decimal precision collapses tiny metrics to identical ticks,
    // which also breaks Svelte's keyed chart elements. Keep significant digits.
    const tick = Number(v.toPrecision(15));
    if (out.at(-1) !== tick) out.push(tick);
    if (v + step <= v) break;
  }
  return out;
}
