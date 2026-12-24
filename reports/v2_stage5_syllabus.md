# Version 2, stage V5: teaching the exam syllabus did not work

24 December 2026. Start: the V3b model (`checkpoints/grpo-code-comp-v1`). It was first trained on 4,000 worked solutions of 128 new question types and
3,000 older code examples (`checkpoints/sft-v5-r0`, 34 min), then with GRPO for 450 steps (4 h, `checkpoints/grpo-v5`). Settings, limits and the
success rule were fixed before the training. Greedy, code mode, at most 4,096 tokens, 1,000 questions per set (8B on the composed sets: 500); differences are paired, in points, with 95 % intervals.

**Result: the model learned the trained types and nothing beyond them.** The success rule was a significant gain on real exam questions. There is none.

| Real questions (133 from GATE, mean of 8 samples) | Accuracy | V5 minus this |
|---|---|---|
| Qwen3-1.7B, text | 20.5 | |
| v1 (released), text | 21.8 | -3.6 (-9.0 to +1.9), p = 0.21 |
| **V5, code** | **18.2** (13.1-23.9) | |
| V3b (start of this training), code | 15.0 (9.9-20.4) | +3.2 (-1.6 to +8.1), p = 0.21 |
| Qwen3-4B, text | 38.8 | -20.6 (-27.1 to -14.3) |
| Qwen3-8B-FP8, text | 48.1 | -29.9 (-36.7 to -23.4) |

The answer format is part of this comparison. All six models measured in both modes score 4 to 9 points lower with (untrained) code than with text; v1 has 16.4
with code. V5 is not clearly worse than v1, but it is not better in either reading.

| Generated tests | V3b | **V5** | 8B, code | V5 minus V3b |
|---|---|---|---|---|
| `test_new`: 128 new types, trained | 20.6 | **98.6** | 59.4 | +78.0 |
| `test_new_chain`: 8 new chains, never trained | 0.1 (1 of 800) | **0.0** (0 of 800) | 13.2 | -0.1 |
| `test_id` | 98.1 | 98.7 | 54.1 | +0.6 (-0.5 to +1.7) |
| `test_comp_new` | 67.2 | 62.5 | 24.8 | -4.7 (-7.2 to -2.1) |
| `test_comp_deep` | 84.6 | 65.3 | 25.8 | **-19.3** (-22.4 to -16.4) |
| `test_ood` | 34.3 | 13.4 | 20.0 | **-20.9** (-23.6 to -18.2) |

`test_new` means "formulas learned", nothing more: these formulas were taught by us. Two older sets fell by far more than the 5 points
that had been set as the limit. `test_missing`: 0 of 200 incomplete questions refused, 199 of 200 complete twins right, as expected without refusals in training.

## Why

* **Zero is real.** One answer of each of the 8 new chains was read; the reference is right and the formula is wrong. The model knows each step from training,
  but writes a new formula instead of joining the steps. Examples: induced drag at an angle of attack without the finite-wing correction of the lift slope;
  equivalent airspeed as Mach number times speed of sound, without the density ratio; pitot pressure as the static pressure behind the shock.
* **The worked solutions taught a habit of recalling one formula.** They have a one-line plan ("Plan: k = 48 E I / L^3, so ..."). The model writes
  649 of 800 new chains and 72 % of its exam answers in this form. Exam answers in this form are right in 15.5 % of cases, answers with a longer plan in 25.5 %.
  This is a correlation: the one-line form also appears on the harder topics.
* **Practice could not repair it.** At the start of GRPO the model already had 97 % on the new types, so there was little left to learn from, and only 12 of 128
  new types were chains. `val_hard` stayed at 14.7 to 20.0 %, with 51 of the 60 right answers in 2 of its 6 chains.
* **Older skills were displaced.** `breguet_mach_range` fell from 86 to 41 %, tube buckling from 24 to 3 %. Propeller range from a polar rose from 1 to 23 %.
  Whether the first or the second training did this was not measured.
* **The size of the model shows on real questions.** The five trained 1.7B models are between 15 and 23 %, none better than the untrained one (20.5 %); the 4B and 8B models have 39 and 48 %.

No sign of reward hacking: 18,512 right training answers of the last 150 steps were searched for typed-in results, several answer lines, exception handlers
and file access, with no hit. No request errors in any run.

## "Not enough information"

Tried first and dropped. With 500 refusals among the examples 11 % of the `val_new` and 35 % of the `val_hard` answers refused a solvable question, with 250
refusals 4 and 23 %, while 80 to 88 % of the incomplete questions were not recognised. The model tied the refusal to question types, not to missing values.

## Consequences

* V5 is not the final model. **V3b is the best model for generated questions**: better or level on every set that existed before V5. On GATE it was measured afterwards, when it was
  chosen for the release: 15.0 %, significantly below v1 (`v2_stage6_release.md`).
* What version 2 shows: calculation in code plus practice on composed problems generalises to new combinations *of the trained formulas*.
  It does not help on real exam questions, and neither did teaching the syllabus with short worked solutions.
* Not tried: worked solutions that derive a result step by step, many more trained chains, a larger student.
