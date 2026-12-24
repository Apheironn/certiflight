# Version 2, stages V1 and V2: real questions, composed problems, code mode

22 December 2026. No training yet: this report measures the existing models on the new tests.
"v1" is the released model (`checkpoints/grpo-v1`, distillation + GRPO). Differences are paired over the same questions, in
points, with 95 % bootstrap intervals (`python -m certiflight.paired`).

## Real exam questions: version 1 gained nothing measurable

133 numeric questions from official GATE papers (102 Aerospace 2021-2026, 31 from other 2026 papers), graded with the
official answer ranges. Mean of 8 samples per question, at most 2,048 tokens.

| Model | text | vs base | code (`pot`) | 2026 only, text (n=48) | covered formulas, text (n=11) |
|---|---|---|---|---|---|
| Qwen3-1.7B base | 20.5 | | 16.5 | 20.6 | 25.0 |
| distillation | 20.2 | −0.3 | 16.4 | 21.1 | 28.4 |
| GRPO only | 22.7 | +2.3 (−2.5 to 7.2) | 14.1 | 24.0 | 29.5 |
| **v1 (both)** | **21.8** | **+1.3 (−3.0 to 5.5)** | 16.4 | 24.5 | 36.4 |
| Qwen3-4B | 38.8 | +18.3 (13.3 to 23.8) | 32.0 | 37.0 | 46.6 |
| Qwen3-8B-FP8 | 48.1 | +27.6 (22.2 to 33.2) | 38.8 | 44.3 | 70.5 |

* **On `test_id` v1 beats the 4B model by 30 points; on real questions it is 17 points behind.** Version 1 learned our
  problem types, not aerospace engineering. Its training covers the formulas of only 11 of the 133 questions.
* On those 11 the order is the expected one (25 to 36 %), but 11 questions prove nothing.
* The older code prompt (`pot`) is worse than text for every model on real questions. The new one (`code_si`) was not run
  here: GATE is kept for the final model.
* All 133 answers of one model were compared by hand with the official ranges. The grading is fair; one answer was
  lost to its format ("√2/2").

## Composed problems

Two or more trained formulas in one question, where the intermediate value is not given. 1,000 questions per set for the
1.7B models, the first 500 for 4B and 8B; greedy, at most 4,096 tokens.

* `test_comp_new`: 7 pairs of formulas that are kept out of all training data.
* `test_comp_deep`: chains of 3 or 4 formulas, 79 % of them with a held-out pair.

| Model | mode | `test_comp_new` | vs v1 | `test_comp_deep` | vs v1 |
|---|---|---|---|---|---|
| Qwen3-1.7B base | text | 0.9 | −33.4 | 0.3 | −23.5 |
| Qwen3-1.7B base | code | 4.0 | −30.3 | 0.3 | −23.5 |
| distillation | text | 16.8 | −17.5 | 7.2 | −16.6 |
| GRPO only | text | 24.5 | −9.8 (−12.8 to −7.0) | 10.7 | −13.1 |
| **v1 (both)** | text | **34.3** | | **23.8** | |
| Qwen3-4B | text | 17.4 | −18.8 | 9.6 | −13.0 |
| Qwen3-4B | code | 10.4 | −25.8 | 8.0 | −14.6 |
| Qwen3-8B-FP8 | text | 23.4 | −12.8 (−17.8 to −7.8) | 15.2 | −7.4 (−12.2 to −2.4) |
| Qwen3-8B-FP8 | code | 24.8 | −11.4 (−16.4 to −6.4) | 25.8 | +3.2 (−2.4 to 8.6) |

* **Version 1 can combine formulas it was trained on, and better than the untrained 4B and 8B models.** This corrects our
  earlier statement that "the students did not learn to combine skills". That came from three composition types.
* **It depends on the pair.** v1 on `test_comp_new`: turn rate from Mach 84 %, Reynolds number from Mach 74 %, bolt shear from
  dynamic pressure 42 %, turn radius from stall speed 28 %, endurance from drag polar 8 %, propeller range from drag polar 3 %,
  second rocket burn 1 %.
* The four v1 failures read in full were wrong plans: the lift-to-drag ratio in place of the range formula, a delta-v
  subtracted as if it were a mass, the first burn ignored, sea-level density at altitude.
* Code helps the 8B model on long chains (+10.6, 6.6 to 14.8) but not on pairs (+1.4, −3.0 to 5.6). It hurts the 4B model on
  pairs (−7.0) and changes nothing on long chains (−1.6, −5.0 to 1.8).

## Code mode

* New prompt `code_si` (prompt version p4, frozen): short plan, then a Python program in SI units. The rival prompt with unit
  objects lost on the validation sets, 12.5 against 29.0 % on average over two models and two sets.
* Programs run without network and without access to the project files; 128 programs take 3.4-4 s, so the reward step
  adds about 4 s to a 50 s training step.
* **v1 cannot be used in code mode**: it wrote a program in 1 of 1,000 answers. A code model has to start from the base model.
* **The teacher is weak exactly where data is needed.** 8B in code mode on 14 training pairs (200 validation questions):
  5 pairs at 50-93 %, 5 pairs at 7-21 %, 4 pairs at 0 % (jet range and climb rate from the drag polar, climb rate from
  level-flight drag, dynamic pressure at altitude). Two of the programs read had a wrong exponent in the ISA density formula.
  Pairs without a right program give no distillation data, and hardly any signal in GRPO.

## A token limit that was too short

* The first run on the composed sets stopped answers at 1,536 tokens, as in version 1. 72 % of the v1 answers on the long chains
  were cut off, and the score was 8.1 instead of 23.8 %. All numbers above use 4,096.
* Version 1 was therefore measured again on its own test sets with 4,096 tokens (1,000 items each, `test_id` / `test_ood`):

| Model | old, 1,536 tokens | new, 4,096 tokens |
|---|---|---|
| base | 16.3 / 0.8 | 16.3 / 0.7 |
| distillation | 55.9 / 1.7 | 56.0 / 2.1 |
| GRPO only | 64.2 / 2.3 | 64.4 / **4.3** |
| v1 (both) | 74.8 / 6.3 | 74.4 / 6.4 |

* **The published results hold, with one correction**: GRPO only on `test_ood` is 4.3 %, not 2.3 % (+2.0, 0.7 to 3.4), because
  22 % of its answers had been cut off. The lead of v1 over it there shrinks from 4.0 to 2.1 points (0.3 to 4.0).
* From now on every text run uses 4,096 tokens. The 4B and 8B models were not measured again (2 and 6 % cut off on `test_ood`).

## Consequences for V3

1. **The bar is higher than expected.** The rule fixed in the plan (10 points above version 1) now means at least
   **44.3 %** on `test_comp_new`. The rule stays as it is.
2. **Proposed change of order: text + composed problems first, code second.** Both runs are in the plan already (V3 and V4).
   Text first is the cleaner experiment: same start (`sft-v1`), same steps and same reward as version 1, only the
   training questions differ. It needs no teacher data, and the model starts at 17 %, not near 0 %.
   The code run would change three things at once and start from teacher data with holes in it.
3. Composed training questions are not expected to raise the GATE score by themselves, because they add no formulas. That is
   the job of V5.

Runs: `runs/*_gate_v1`, `runs/*_gate_v1-k8`, `runs/*_v2-4k`, `runs/*_p2-full-4k` (WSL clone only).
