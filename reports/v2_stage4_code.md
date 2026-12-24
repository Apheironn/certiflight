# Version 2, stage V3b: the model writes the calculation as code

23 December 2026. Qwen3-1.7B, first distilled on verified programs (`checkpoints/sft-code-v1`), then GRPO in code mode with the mixture of
V3a, half single and half composed questions (`checkpoints/grpo-code-comp-v1`, 450 steps, 5.3 h). The model writes a short plan
and one Python program; the program computes the answer. Greedy, at most 4,096 tokens, 1,000 questions per set. "V3a" is the same
training with text answers, "v1" is the released model. Differences are paired, in points, with 95 % bootstrap intervals.

| Test set | v1, text | V3a, text | distilled, code | **V3b, code** | V3b − V3a |
|---|---|---|---|---|---|
| `test_id`: 25 trained types, new numbers | 74.4 | 71.7 | 82.3 | **98.1** (97.2–98.9) | **+26.4** (23.6 to 29.1) |
| `test_comp_new`: 7 pairs never trained | 34.3 | 49.9 | 51.1 | **67.2** (64.4–69.9) | **+17.3** (14.3 to 20.3) |
| `test_comp_deep`: chains of 3-4 formulas, never trained | 23.8 | 56.7 | 49.2 | **84.6** (82.2–86.9) | **+27.9** (24.5 to 31.3) |
| `test_ood`: 4 held-out types | 6.4 | 10.1 | 2.8 | **34.3** (31.4–37.1) | **+24.2** (20.8 to 27.8) |

Larger models without training, also with code (first 500 questions on the composed sets for 4B and 8B):

| Code mode | `test_id` | `test_ood` | `test_comp_new` | `test_comp_deep` |
|---|---|---|---|---|
| Qwen3-1.7B | 25.3 | 1.0 | 4.0 | 0.3 |
| Qwen3-4B | 47.9 | 13.9 | 10.4 | 8.0 |
| Qwen3-8B-FP8 | 54.1 | 20.0 | 24.8 | 25.8 |
| **V3b (1.7B)** | **98.1** | **34.3** | **67.2** | **84.6** |

The trained 1.7B model is ahead of the 8B model on all four sets. On `test_ood` this comes from one type: `breguet_mach_range` (86 against 0 %). On
the other three held-out types the 8B model is better, 27 against 17 % on average; it knows more formulas.

**Decision.** The rule fixed before the run was: use the mode with the higher mean on `val` and `val_comp`. Code 99.2 / 100.0, text 73.4 / 78.5.
Code is used for V5.

## Is it real?

Results this high were first treated as a possible fault or a reward hack. Checked:

* **Programs read, right and wrong.** They convert units, apply the formula and print the result. None of the 4,000 test programs opens
  a file, uses `exec` or `eval`, or looks at its surroundings.
* **The inputs are used.** For all 2,842 right programs every number of the question was changed in turn. In 2,769 the output changes for each of them. Most of
  the other 73 are correct physics (the altitude cancels in the dynamic pressure at stall speed) or limits of the check (a coefficient of 2 next to
  the 2 of a formula).
* **One group is lucky.** All 11 right answers on `banked_stall_speed` ignore the bank angle; at 15 degrees that error is smaller than
  the tolerance. Without them `test_ood` is 33.2 %. The other models were not corrected for this.
* The training questions, the test pairs and the chains do not overlap: `test_comp_new` and `test_comp_deep` hold pairs and depths that are not in training.

## What it shows

* **Code repaired more than arithmetic.** The V3a report expected at most 12, 4 and 10 points, the share of answers up to 5 % off. The gain is
  26, 17 and 28. That limit was wrong: it left out that training itself works better when a right formula also gives a right answer.
* **Practice did learn jet range, against what the plan said.** `breguet_jet_range` went from 3 right samples in the first 224 to 168 of the last 184, jet
  endurance from 0 of 184 to 125 of 168. Only 6 and 9 programs of these types were in the distillation data. In text mode the same questions never took off.
* **It carries over.** `breguet_mach_range`, a held-out type that needs jet range and the speed of sound together, goes from 0 to 86 %. Jet endurance
  from a drag polar, a pair never trained, goes from 0 to 78 %.
* **GRPO, not distillation, brings the transfer**: distillation alone gives 2.8 % on `test_ood`, GRPO 34.3 %.
* The loss above 11 km seen in V3a is gone: 32 of 32 questions above, 47 of 47 below.

## What still fails

| Type | V3b | What goes wrong in the programs read |
|---|---|---|
| `banked_stall_speed` (held out) | 4 | the bank angle is read, then not used |
| `euler_buckling_tube` (held out) | 24 | wrong formula for the second moment of area |
| `fuselage_hoop_stress` (held out) | 22 | pressure difference taken the wrong way round (44 of 195 only have the wrong sign), or other errors |
| propeller range from a drag polar | 1 | efficiency left out, or drag used twice; the single question is solved to 88 % |
| delta-v of a second burn | 7 | gives the total of both burns, or subtracts the propellant twice (V3a: 18) |
| jet endurance, single and in pairs | 78-80 | most errors: seconds printed as hours |

New formulas are still not learned: the gain on `test_ood` comes mostly from one type whose parts are both trained.

## Limits

* One run, one seed.
* **Not the same start as the text line.** The programs were translated from text solutions of `grpo-comp-v1`, which was already trained on composed
  questions. Part of the lead of the distilled model comes from there. V3b also had 450 steps, V3a 345.
* `test_id` uses the generator and the phrasings of the training set. 98 % means that these 25 calculations are mastered, not that the model
  solves aerospace problems in general. The same generator writes the composed sets.
* Real exam questions (GATE) were not run; they are kept for the final model. Most of them need formulas that are not in the training set, so
  a gain of this size should not be expected there.
* `val` and `val_comp` are at their ceiling and can no longer guide choices. V5 needs harder validation questions.

## Data

`grpo-comp-v1` wrote 4 solutions for each of 10,000 training questions (6,000 single, 4,000 composed); verified ones, and verified teacher
solutions of version 1, were translated by the 8B teacher. 8,769 questions had a solution and 8,270 got a program that is right
within 0.5 % and uses every input. One program per question, 8,030 for training and 240 for validation.

Runs: `runs/20261223-*_code_si_*`, `runs/code-translated-v1`, `checkpoints/grpo-code-comp-v1/samples.jsonl` (WSL clone only).
