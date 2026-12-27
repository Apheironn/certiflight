# Version 2: the released model

24 December 2026. The released model is `grpo-code-comp-v1`, called V3b in the other reports, published as `Certiflight-1.7B-code`. It was chosen because it is
the best model on the generated problems; the later V5 model missed its goal (`v2_stage5_syllabus.md`). After this choice it was run once on the real exam questions.

## Real exam questions: worse than version 1

133 numeric GATE questions, 8 samples each at temperature 0.7, mean accuracy; paired differences with 95 % bootstrap intervals.

| Model | Accuracy | This model minus it |
|---|---|---|
| **Version 2, code** | **15.0** (9.9-20.4) | |
| Version 1, text | 21.8 (16.4-27.5) | **-6.8** (-11.5 to -2.3), p = 0.005 |
| Qwen3-1.7B, text | 20.5 (15.2-26.0) | -5.5 (-11.2 to +0.0), p = 0.065 |
| Qwen3-1.7B, code (older prompt `pot`) | 16.5 (11.7-21.8) | -1.5 (-7.0 to +3.6) |
| Qwen3-8B-FP8, text | 48.1 (41.2-55.3) | -33.1 (-40.0 to -26.7) |

* **Training on 25 problem types, however well it works on them, does not help on an exam that asks for other formulas.** Training covers the formulas of only 11 of the 133 questions.
  Added on 27 December: this is only part of the reason. On those 11 the model has 39.8 %, and it depends on the wording of the question (`v2_stage7_question_forms.md`).
* Against the untrained model in the same kind of answer (code) there is no significant difference. Every model measured both ways scores 4 to 9 points lower when it writes code
  for these questions, so the answer format probably explains part of the loss. This was not tested for version 2, which only answers in code.
* 68 % of the answers are programs that run and give a wrong value, 15 % give no readable answer. No request failed.
* This is the second model run on GATE in version 2, after V5 (18.2 %). Both are reported; nothing was chosen by this result.

On the V5 test sets, for completeness: `test_new` 20.6 % (types it was never taught), `test_new_chain` 0.1 %.

## What agreement is worth

The MCP server samples 8 programs and returns the majority answer. Right answers out of all questions with that many equal votes (temperature 0.7, 1,000 questions per set):

| Votes for the majority answer | `test_id`, trained types | `test_comp_new`, new pairs | `test_ood`, held-out types | GATE (133) |
|---|---|---|---|---|
| 8 of 8 | 933 / 938 (**99 %**) | 540 / 560 (**96 %**) | 134 / 437 (**31 %**) | 9 / 14 |
| 7 | 25 / 28 | 61 / 94 (65 %) | 55 / 94 (59 %) | 4 / 10 |
| 5-6 | 21 / 25 | 46 / 161 (29 %) | 75 / 171 (44 %) | 3 / 20 |
| 0-4 | 4 / 9 | 36 / 185 (19 %) | 89 / 298 (30 %) | 6 / 89 |
| All (majority vote) | 98.3 % | 68.3 % | 35.3 % | |
| Average single sample | 97.5 % | 65.2 % | 31.4 % | |

* **Agreement is now a good signal wherever the model knows the formulas, also in new combinations.** Version 1 had 88 % on trained types.
* **It still fails without warning on unknown types.** On the held-out types 122 of the 134 unanimous right answers belong to one type (Breguet range at a given Mach number, 122 of 122). On the
  three others 12 of 315 unanimous answers are right. The worst case is the stall speed in a banked turn: 237 of 250 questions are answered unanimously, 11 of them right,
  because the model ignores the bank angle and happens to land within the tolerance.
* On the exam the model is rarely unanimous (14 of 133), and then 9 answers are right. This is too few to rely on.

## Tools

`certiflight.mcp_server` runs the programs in `certiflight.sandbox` and refuses to start where the kernel cannot isolate them. `--mode cot` serves version 1 as before.
The released weights are bf16; quantised variants of version 2 were not made.
