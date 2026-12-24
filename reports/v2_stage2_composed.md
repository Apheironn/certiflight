# Version 2, stage V3a: training on composed problems

22-23 December 2026. GRPO from `sft-v1`, as in version 1, but half of the training questions join two formulas (14 pairs).
Text answers, no code. Model: `checkpoints/grpo-comp-v1`. "v1" is the released model. Differences are paired over the same
1,000 questions, in points, with 95 % bootstrap intervals. Greedy, at most 4,096 tokens.

| Test set | sft-v1 (start) | v1 | **V3a** | V3a − v1 |
|---|---|---|---|---|
| `test_comp_new`: 7 pairs never trained | 16.8 | 34.3 | **49.9** (46.9–53.1) | **+15.6** (12.3 to 18.9) |
| `test_comp_deep`: chains of 3-4 formulas, never trained | 7.2 | 23.8 | **56.7** (53.6–59.7) | **+32.9** (29.2 to 36.6) |
| `test_id`: single formulas | 56.0 | 74.4 | 71.7 (69.0–74.5) | −2.7 (−5.6 to 0.3) |
| `test_ood`: 4 held-out types of version 1 | 2.1 | 6.4 | **10.1** (8.2–12.0) | **+3.7** (1.5 to 6.0) |

**All three conditions fixed before the run are met**: `test_comp_new` at least 20 % (49.9), at least 10 points above v1 (+15.6),
`test_id` at least 70 % (71.7). The last one is met narrowly.

## What it shows

* **Practice on some pairs carries over to other pairs and to longer chains.** The model never saw a chain of three formulas in
  training, yet solves 56.7 % of them. Chains that contain a pair outside the training set rise from 21 to 55 %.
* On the long chains it is far ahead of the best larger model measured, the 8B teacher with code (+30.8 on the same 500 questions).
* **A pair works only if both formulas are known.** The gain comes from pairs whose parts the model can do:

| `test_comp_new` pair | v1 | V3a |
|---|---|---|
| turn rate from Mach | 84 | 87 |
| turn radius from stall speed | 28 | 85 |
| bolt shear from dynamic pressure | 42 | 80 |
| Reynolds number from Mach | 74 | 78 |
| delta-v of a second burn | 1 | 18 |
| propeller range from drag polar | 3 | 0 |
| jet endurance from drag polar | 8 | 0 |

  Endurance and range are solved in 0-10 % of the single questions too. In the ones read, the lift-to-drag part is right and
  the range or endurance formula is wrong.
* `test_ood`: hoop stress from two altitudes rises from 4 to 27 %. The two other composition types stay at 0-4 %, and the one new
  formula (tube buckling) falls from 16 to 9 %.

## What got worse

* **Atmosphere above 11 km**: 69 to 25 % on 32 `test_id` questions (below 11 km: 66 to 60 %, 47 questions). The model uses the formula of
  the lower layer. A likely reason: only 7 % of the composed altitude questions are above 11 km, against 23 % of the single ones.
* **Rounding**: 10.8 % of the `test_id` answers are 1-2 % off (v1: 8.2 %). Composed questions accept 2 %, single ones 1 %, so
  training may have rewarded coarser arithmetic. With a 1 % limit the composed results are lower, but the gain stays: 27.1 to 38.4 %
  (new pairs) and 14.6 to 38.2 % (long chains).

## Is the gain real?

* Correct and wrong answers were read. The right ones compute the hidden quantity (density, stall speed) as a step of its own.
* No sign of reward hacking in the training samples: 98 % of all 44,160 give a readable final answer with a valid unit.
* The run is not favoured: the 8-hour limit stopped it at 345 steps, version 1 had 450.

## Limits

* One run with one seed. The answer limit during training was 2,048 tokens instead of 1,536, a second difference from version 1.
* The questions come from the same generator and use its phrasings. Nothing here says that real exam questions improve: the model has
  learned no new formulas, and GATE was not run (it is kept for the final model).
* 32 questions above 11 km are few; the drop is large enough to see, its size is uncertain.

## Where the rest is lost

| Share of answers, V3a | right | up to 5 % off | wrong by more, or no answer |
|---|---|---|---|
| `test_id` | 71.7 | 12.0 | 16.3 |
| `test_comp_new` | 49.9 | 4.1 | 46.0 |
| `test_comp_deep` | 56.7 | 10.0 | 33.3 |

The middle column is mostly arithmetic, the part that code could repair: up to 12, 4 and 10 points. The last column is mostly
knowledge: missing or wrong formulas, which code does not add.

Runs: `runs/20261223-*_certiflight-grpo-comp-v1_*`, `checkpoints/grpo-comp-v1/samples.jsonl` (WSL clone only).
