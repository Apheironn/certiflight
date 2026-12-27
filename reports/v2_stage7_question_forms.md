# Version 2: does the model know the formulas, or our way of asking?

27 December 2026. The released model (V3b, `Certiflight-1.7B-code`) has 98.1 % on new problems of its 25 trained types and 15.0 % on real exam questions. The first
explanation was that the exam asks for other formulas. That is true for most of its questions, but not for all of them:

| GATE, mean of 8 samples | 11 questions with a trained formula | the other 122 |
|---|---|---|
| **Version 2, code** | **39.8** | 12.8 |
| Version 1, text | 36.4 | 20.5 |
| Qwen3-1.7B, text | 25.0 | 20.1 |
| Qwen3-8B-FP8, text | 70.5 | 46.1 |

Eleven questions are too few for a conclusion about training (version 2 minus the untrained model: +14.8, 95 % interval -10.2 to +39.8), but 39.8 % is far from 98 %.
One example: asked for L/D from a glide angle, the model was wrong 8 of 8 times, although glide range is a trained type. So the same calculations were tested in other forms.

## Test

`python -m certiflight.forms --out data/v3 --exclude data/v0 data/v1`: 500 new problems, 20 per trained type, each asked in four forms (2,000 questions).

| Form | Example |
|---|---|
| `direct` | the phrasing of the training generator |
| `reworded` | "How many metres forward can an airplane glide in still air for each metre it sinks, at best?", or a bare list of symbols and values |
| `extra` | the `direct` question after a sentence with two irrelevant values (flight hours, tyre pressure) |
| `inverse` | the result is given and one of the inputs is asked: "... covers 56.98 km in still air until it lands. What is its lift-to-drag ratio?" |

The inverse answers were checked against formulas written by hand. Tolerance 1 % (2 % for `inverse` and Reynolds number). Greedy, at most 4,096 tokens, no failed requests.
The set is only for testing and was never used for training.

**Rule, written before the runs:** a model counts as tied to our question forms if it loses at least 10 points against `direct` *and* at least 10 points more than the untrained 8B
model in its better mode (code). What the 8B model loses as well is difficulty of the form.

## Result

| Accuracy in % | `direct` | `reworded` | `extra` | `inverse` |
|---|---|---|---|---|
| **Version 2, code** | **98.4** | **76.4** | **91.8** | **62.4** |
| Version 1, text | 73.4 | 64.8 | 67.2 | 56.4 |
| Qwen3-1.7B, text / code | 19.8 / 22.2 | 15.4 / 21.6 | 18.8 / 24.0 | 15.4 / 18.8 |
| Qwen3-4B, text / code | 45.2 / 44.0 | 42.4 / 36.0 | 45.0 / 38.8 | 44.4 / 34.2 |
| Qwen3-8B-FP8, text / code | 40.6 / 53.4 | 45.8 / 50.4 | 36.2 / 50.4 | 52.6 / 48.2 |

| Points lost against `direct` (95 % interval) | `reworded` | `extra` | `inverse` |
|---|---|---|---|
| Version 2 | 22.0 (18.4-25.6) | 6.6 (4.2-9.2) | 36.0 (31.8-40.2) |
| Qwen3-8B-FP8, code | 3.0 (-0.8 to 7.0) | 3.0 (-0.6 to 6.8) | 5.2 (0.8-9.6) |
| Difference | **19.0** (13.8-24.4) | 3.6 (-0.8 to 8.2) | **30.8** (24.6-37.0) |
| Tied to our form? | **yes** | no | **yes** |

* **By the rule the model is tied to our wording and to our direction of asking.** 98 % describes our questions, not the calculations as such. Resampling whole problem
  types instead of problems gives the same verdict, with wider intervals (difference 6.0 to 33.4 for `reworded`, 17.8 to 45.0 for `inverse`).
* **It did not only learn sentences.** In every form it is far above the model it was trained from (+43.6 points or more, code) and above the untrained 8B model
  (+26.0 on `reworded`, +14.2 on `inverse`, code).
* **Version 1 shows it more weakly:** tied for `inverse` (17.0 points lost, 11.8 more than 8B), not for `reworded` (8.6). It has less to lose.
* **Irrelevant values are mostly ignored.**

A limit of the rule: a model with 98 % can lose more points than one with 53 %. Of the problems a model solves in `direct`, version 2 still solves 77 / 93 / 63 % in the
other three forms, 8B 79 / 81 / 72 %. Part of the 8B losses is chance, because it solves many types only some of the time. On the 12 types where
8B has at least 70 % in `direct`, version 2 loses 11 (`reworded`) and 23 points (`inverse`), 8B 2.5 and 13. These comparisons were made after seeing the results. They make the effect smaller but do not remove it.

## Where it fails

* **It depends on the type.** Twelve of the 25 types keep 19 or 20 of 20 right when reworded. Eight types lose 5 or more of 20: jet range falls from 19 to 2, jet endurance from
  17 to 2, propeller range from 18 to 0. Version 1 could solve almost none of these three; version 2 learned them, but only in our wording.
* **Full sentences are harder than symbols:** 66.1 % on reworded questions in full sentences, 86.5 % on bare lists of values.
* **A changed question brings up a wrong formula.** The end deflection of a "bar that sticks out of a wall" is computed as the stretching of a rod; the climb
  rate from a bare list of m, V, T and D becomes a square root that does not use V.
* **It does not turn formulas round reliably.** Density to altitude: 0 of 20, pressure to altitude: 1 of 20, against 20 of 20 forwards. For L/D from distance and height some answers are
  a program that prints 0.0, or a text saying that information is missing. Types with a simple inverse stay at 18 to 20 (true airspeed, stall speed, thermal stress).
* The errors are of method. Only 3 of the 347 wrong answers in the three new forms are within 5 % of the right value.

## What this means

* The generated tests of version 2 (new numbers, new pairs, longer chains) all use the generator's phrasing and direction. They show that the model combines calculations, not that it
  recognises them in other words. This limit was named before ("a few phrasings per type"), but its size was not known.
* The exam result has at least two causes: most questions need formulas that were never trained, and trained formulas are only partly available when the question looks different.
  A third candidate is the answer format (`v2_stage6_release.md`). This test does not measure how much each contributes.
* **The training questions have exactly three wordings per type and only one direction.** More wordings and inverse questions in training are the obvious remedy. It has not been tested, and
  the test would need wordings that are kept out of training.
