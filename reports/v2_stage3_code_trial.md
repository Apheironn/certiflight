# Version 2, trial for V3b: from verified text solutions to programs

23 December 2026. Question: can the 8B teacher write enough right programs to train a code model? Working alone it leaves holes, so
here it gets a solution written by our own text model (`grpo-comp-v1`) and turns it into a program.

200 training questions: 10 for each of the 14 trained pairs and for 6 single types that are weak in code. Text model: 8 samples per question,
and the verified one closest to the reference is passed on. Teacher (Qwen3-8B-FP8, code prompt p4): 4 programs per question, temperature 0.7.
A question is *covered* if at least one program is right and changing any number of the question changes its output.

| | teacher alone | with a verified text solution |
|---|---|---|
| right programs | 245 of 800 (31 %) | 677 of 716 (95 %) |
| questions with a right program | 110 of 200 | 179 of 200 |
| **covered questions** | 108 of 200 (54 %) | **174 of 200 (87 %)** |

| Weakest for the teacher alone (covered, of 10) | alone | with solution |
|---|---|---|
| climb rate from drag polar | 0 | 9 |
| jet range from drag polar | 0 | 0 |
| glide range from drag polar | 1 | 10 |
| Reynolds number (single) | 2 | 10 |
| turn rate from stall speed | 3 | 9 |

* **Both rules fixed before the trial are met**: at least 70 % covered (87 %), and most pairs that the teacher covers to 20 % or less reach
  50 % (2 of 3).
* **The limit is now the text model**: every question it solved (179) also got a right program. Jet range stays empty because the text
  model never solves it.
* No program mentions the given solution, and the ones read compute each step from the inputs. The check on inputs is strict: the
  three flagged programs that were read are right (a result printed with two digits; constant temperature above 11 km).
* The check itself had a defect in the first count: "148 GPa" written as `148e9` counted as missing. It was fixed for both columns after
  the first result was seen. Before the fix, 78 % were covered (rule met) and 2 of 4 weak pairs reached 50 % (rule not met).
* Limits: 10 questions per type, all from the generator. The result is about training data, not yet about a trained code model.
