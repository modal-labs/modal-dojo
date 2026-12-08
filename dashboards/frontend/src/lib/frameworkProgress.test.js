import assert from "node:assert/strict";
import test from "node:test";
import { readFrameworkProgress, progressLabel } from "./frameworkProgress.js";

test("reports completed steps with a known or unknown horizon", () => {
  for (const [p, label] of [
    [{ current: 1, total: 1 }, "Step 1 / 1"],
    [{ current: 3, total: null }, "Step 3"],
    [{ current: 0, total: 10 }, "Step 0 / 10"],
  ]) assert.equal(progressLabel(readFrameworkProgress({ framework_progress: p })), label);
});

test("missing progress is unknown, not zero", () => {
  for (const p of [null, {}, { current: null, total: 10 }, { current: -1 }, { current: NaN }]) {
    assert.equal(readFrameworkProgress({ framework_progress: p }), null);
  }
});
