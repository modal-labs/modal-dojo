import assert from "node:assert/strict";
import test from "node:test";

import { evalCardSeries, evalCardSeriesByRollout } from "./evalCards.js";

test("evalCardSeries charts each card's value by step, with one standard error either side", () => {
  const records = [
    { step: 4, cards: { "A score": { value: 0.5, standard_error: 0.1 }, cost: { value: 2 } } },
    { step: 2, cards: { "A score": { value: 0.25, standard_error: 0 } } },
  ];
  assert.deepEqual(evalCardSeries(records), [
    {
      name: "A score",
      data: [
        { x: 2, y: 0.25, lo: 0.25, hi: 0.25 },
        { x: 4, y: 0.5, lo: 0.4, hi: 0.6 },
      ],
    },
    { name: "cost", data: [{ x: 4, y: 2 }] },
  ]);
});

test("evalCardSeries skips records and cards it can't chart", () => {
  const records = [
    { step: 1 },
    { step: 2, status: "running", cards: {} },
    { step: "x", cards: { a: { value: 1 } } },
    { step: 3, cards: { a: { value: null }, b: { value: "n/a" }, c: null } },
    null,
  ];
  assert.deepEqual(evalCardSeries(records), []);
  assert.deepEqual(evalCardSeries(undefined), []);
});

test("evalCardSeriesByRollout puts each step's value at the rollout its checkpoint was saved after", () => {
  const records = [{ step: 2, cards: { score: { value: 0.5 } } }];
  assert.deepEqual(evalCardSeriesByRollout(records), [
    { name: "score", data: [{ x: 1, y: 0.5, step: 2 }] },
  ]);
});
