import assert from "node:assert/strict";
import test from "node:test";
import { niceTicks } from "./ticks.js";

test("single-point tiny metrics retain distinct, nonzero axis ticks", () => {
  for (const value of [1.3073986337985845e-13, 1.6200374375330284e-12,
    2.2737367544323206e-12, 9.663381206337363e-13]) {
    for (const sign of [-1, 1]) {
      const center = sign * value;
      const pad = value * 0.08;
      const ticks = niceTicks(center - pad, center + pad);
      assert.ok(ticks.length >= 2);
      assert.equal(new Set(ticks).size, ticks.length);
      assert.ok(ticks.every((t) => t >= center - pad && t <= center + pad));
      assert.ok(ticks.every((t, i) => i === 0 || t > ticks[i - 1]));
    }
  }
});

test("ordinary, zero-crossing and degenerate ranges", () => {
  assert.deepEqual(niceTicks(0, 1), [0, 0.5, 1]);
  assert.deepEqual(niceTicks(-1, 1), [-1, -0.5, 0, 0.5, 1]);
  assert.deepEqual(niceTicks(1, 1), []);
  assert.deepEqual(niceTicks(NaN, 1), []);
  assert.deepEqual(niceTicks(0, Infinity), []);
  assert.deepEqual(niceTicks(0, 1, 0), []);
});
