# Version 2: practice with other wordings and reversed questions (V6)

28 December 2026. [The test of question forms](v2_stage7_question_forms.md) showed that the released model (V3b, `Certiflight-1.7B-code`) is tied to the way its training questions are
asked: 98 % in the training phrasing, 76 % reworded, 62 % reversed. The obvious remedy was tried: more wordings and reversed questions in training. **It missed the goal that was fixed
before the training. Reversed questions improved a lot, other wordings only a little. V3b stays the released model.**

## Training

GRPO from V3b, 450 steps, about 6.7 hours including a restart, same method and learning rate as before. Every group of questions is made by the program that also makes the reference answer.

| Part | Share | Content |
|---|---:|---|
| Reworded | 35 % | 680 new wordings for all 25 types, written by Qwen3-8B, each one read; 15 % with irrelevant values |
| Reversed | 35 % | 15 of the 25 types, with several unknowns each; the other 10, drawn at random, never appear reversed |
| Combined problems | 20 % | the set V3b was trained on |
| Old wording | 10 % | the generator's original phrasing |

The test wordings were written by another author (Claude) and were kept out of training; training wordings close to them were removed. The run stopped once with a CUDA "unknown error" at
step 72 and continued from the checkpoint of step 50. The model of the last step was measured, as fixed before.

## Result against the rule

Greedy, at most 4,096 tokens, no failed requests, same questions for both models. 95 % bootstrap intervals over questions.

| Criterion, fixed before the training | V3b | V6 | Gain | Distance to V6 in the old wording | Verdict |
|---|---:|---:|---|---|---|
| **W**, reworded (500): significant gain and distance at most 10 | 76.4 | 80.4 | +4.0 (0.6 to 7.4) | **18.2** (14.8 to 21.8) | **failed** |
| **R1**, reversed, 15 practised types (300): significant gain and distance at most 15 | 60.0 | 86.7 | +26.7 (21.0 to 32.3) | 11.7 (8.0 to 15.7) | met |
| **R2**, reversed, 10 types never reversed in training (200): gain at least 10 | 66.0 | 72.5 | +6.5 (1.0 to 12.5) | 26.5 (20.0 to 33.0) | **failed** |
| **Guard**, no older set more than 5 points lower | | | | | met |

| Guard and other forms | V3b | V6 | Difference |
|---|---:|---:|---|
| 25 types, new numbers (`test_id`) | 98.1 | 98.5 | +0.4 (-0.7 to 1.5) |
| 7 new pairs (`test_comp_new`) | 67.2 | 77.1 | +9.9 (7.2 to 12.6) |
| Chains of 3 or 4 (`test_comp_deep`) | 84.6 | 85.6 | +1.0 (-1.6 to 3.7) |
| 4 held-out types (`test_ood`) | 34.3 | 33.7 | -0.6 (-3.5 to 2.3) |
| `test_forms`, old wording | 98.4 | 98.6 | +0.2 (-0.8 to 1.2) |
| `test_forms`, irrelevant values | 91.8 | 93.2 | +1.4 (-1.6 to 4.4) |

By the rule V3b stays, and the exam questions (GATE) were not run again: that was planned only for a new released model.

## What it learned and what not

* **Reversing a formula was learned type by type.** Speed of sound to altitude went from 55 to 90 %, glide distance to L/D from 40 to 90 %, pressure to altitude from 5 to 50 %, propeller range from 0 to 65 %.
  On types it never practised in reverse the gain is small, and the hard ones did not move: altitude from density 0 of 20 before and after, although altitude from pressure, a close
  relative, was practised. So we may not say that the model learned to turn formulas round.
* **Other wordings: gains and losses.** 48 of the 500 questions became right and 28 became wrong; 10 types improved, 5 fell, 10 are unchanged. Jet endurance rose from 10 to 60 % and jet range from 10 to 45 %,
  but glide range fell from 90 to 60 % and dynamic pressure from 100 to 75 %.
* **It depends on the sentence.** The nine types that were read have two test wordings each, and often one is solved always and the other never. The bar that "sticks out of a wall" is still computed as the
  stretching of a rod (0 of 9), the same beam as "clamped at one end" is right 11 of 11 times.
  "How large is the ratio of inertial to viscous forces" (Reynolds number) is still 0 of 9.
* **So the evidence for a gain on other wordings is weak.** If whole problem types are resampled instead of questions, the interval is -3.0 to +11.2. For the reversed questions it stays
  clear: +16.7 to +36.7 on the 15 practised types.
* **The gain on new pairs is one pair:** propeller range with L/D from the polar went from 1 to 81 %. The other six changed by -9 to +4 points.

Validation during the training looked better than the test: 66 % at the start, 89 % at step 300, 83 % at the end on 100 questions (87.0 % on all 200). Those wordings come from the same 8B model as the
training wordings. A validation set by the author of the training data was, once more, too kind.

## Checks

* The wrong answers that were read (nine types, up to two each) are wrong formulas; the references are right. In the three changed forms 1 of 227 wrong answers is within 5 % of the right value.
* No reward hacking found: no right answer prints a fixed number or comes without a calculation. One right answer is luck (a loop that never improves its first guess, 0.01, for a drag
  coefficient of 0.013).

## Conclusion

Practice moves the limit to the forms that were practised; it does not remove it. A small model that was trained with verified rewards on generated questions became very good at what the generator
asks, in the ways it asks. More wordings helped less than expected, at 25 calculations and one student size. One training run, one mixture: a larger share, more steps or more varied authors might do
better, but the project ends here, as decided before the training.
