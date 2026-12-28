# Teaching a 1.7B model aerospace calculations on one gaming GPU

A small open model can be trained at home to beat models several times its size on a narrow engineering task, and even to combine what it
learned in new ways. On real exam questions it did not get better at all. This page shows both, with the numbers.

## The question

Engineering calculations have a useful property: a program can check the answer. Certiflight generates problems such as
"What is the stall speed of a 21,600 kg aircraft with 143 m² of wing at 440 m?", with SI and imperial units mixed, and a
verifier compares a model's final value and unit with the exact reference. The same check that grades the model can
also train it. How far does that take Qwen3-1.7B?

## Version 1: two ways to learn

* **Distillation:** a larger model, Qwen3-8B, solves training problems. Only solutions that pass the verifier are kept,
  and the small model learns to imitate them.
* **GRPO (reinforcement learning):** the small model writes eight solutions per problem. The verifier marks them, and
  training makes the ones that were right more likely. No larger model is involved.

Accuracy on 1,000 new problems per column. The model does all the arithmetic itself.

| Model | 25 trained types | 4 held-out types |
|---|---|---|
| Qwen3-1.7B, untrained | 16.3 % | 0.8 % |
| Distillation | 55.9 % | 1.7 % |
| GRPO only | 64.2 % | 4.3 % |
| **Distillation, then GRPO** | **74.8 %** | **6.3 %** |
| Qwen3-4B, untrained | 45.0 % | 7.2 % |
| Qwen3-8B, untrained (the teacher) | 42.7 % | 11.2 % |

**The two methods add up.** GRPO can only reinforce a right answer that the model finds by itself, and on some types the untrained model
almost never finds one. Distillation shows it a method, and GRPO then makes it reliable. With this data, GRPO alone also beat distillation
from a teacher five times the size. That is one run of each, so it is a result about this set-up.

Three weaknesses remained: one answer in four was wrong, often through arithmetic slips; the held-out types failed; and all questions were synthetic.

## Version 2: three changes

1. **Practice on combined problems.** Half of the GRPO questions now join two formulas, and the value between them is not given. Tests use
   seven pairs that are never trained, and chains of three or four formulas, although training stops at two.
2. **The model writes the calculation as a program.** It gives a short plan and Python code; the program computes the answer.
3. **A test on real questions:** 133 numeric questions from official GATE engineering exams, with the official answer ranges. They were never used for training.

| Generated tests, 1,000 problems each | Version 1 | **Version 2** | Qwen3-8B, untrained, code |
|---|---|---|---|
| 25 trained types | 74.4 % | **98.1 %** | 54.1 % |
| 7 new pairs of formulas | 34.3 % | **67.2 %** | 24.8 % |
| Chains of 3 or 4 formulas | 23.8 % | **84.6 %** | 25.8 % |
| 4 held-out types | 6.4 % | **34.3 %** | 20.0 % |

**Practice on some combinations carries over to others**, and to longer chains than any in training. An intermediate model that still answered in
text shows which change did what: combined problems alone gave 49.9 and 56.7 % on pairs and chains, code added the rest. Code did more than remove slips.
When a right formula also gives a right number, training gets a clearer signal: jet range, at 0 % through all of version 1, was learned.

## What did not work

| 133 real exam questions, mean of 8 answers | Accuracy |
|---|---|
| Qwen3-1.7B, untrained | 20.5 % |
| Version 1 | 21.8 % |
| **Version 2** | **15.0 %** |
| Qwen3-8B, untrained | 48.1 % |

**Version 2 is worse than version 1 on real questions** (−6.8 points, 95 % interval −11.5 to −2.3). Part of this is the answer format: every model
measured both ways scored 4 to 9 points lower when it wrote code for these questions. No training here gave a measurable gain on them. Most of these
questions need formulas outside the 25 trained types; the larger models know them, the small one does not.

**But missing formulas are not the whole reason.** On the 11 exam questions whose formula was trained, version 2 has 39.8 %, not 98. So, after the release, I asked the 25 trained
calculations in other forms, 500 problems each:

| | Version 2 | Qwen3-8B, untrained, code |
|---|---|---|
| Phrased as in training | **98.4 %** | 53.4 % |
| With irrelevant values | **91.8 %** | 50.4 % |
| Reworded | **76.4 %** | 50.4 % |
| Reversed: result given, an input asked | **62.4 %** | 48.2 % |

By a rule written before the runs, the model is tied to our wording and to our direction of asking. It learned real skill, since it stays ahead of the 8B model in every form, but the
98 % describes our questions and not the calculations as such. The training set had three wordings per type and never asked in reverse. I should have tested this before the release.

**So I tried to teach the missing formulas**, with worked solutions for 128 new problem types from the exam syllabus, followed by GRPO. The model learned them (98.6 %
with new numbers) and nothing else: 18.2 % on the exam, 0 of 800 on eight new combinations of the new formulas, and the older skills got worse
(chains 84.6 to 65.3 %). The solutions were short, and the model picked up the habit of answering with one formula. That model is not released.

**Then I tried the obvious remedy for the wording**: practice on 680 new wordings, all written by the 8B model, and on reversed questions for 15 of the 25 types. Reversed questions of the practised types
rose from 60.0 to 86.7 %, those of the other ten only from 66.0 to 72.5 %, and reworded questions from 76.4 to 80.4 %, far from the 98.6 % in the old wording. No older skill suffered, but
the goal fixed before the training was missed, so version 2 stays as it is. Practice moves the limit to the forms that were practised; it does not remove it.

**Teaching the model to say "not enough information" failed as well.** It refused complete questions of certain types and still answered most of the incomplete ones.

## Things that mattered in practice

* **Read the outputs.** The first baseline said 2.5 %. The model was better than that: the prompt showed a placeholder
  that it copied literally, and the parser read the wrong line. Every such bug was found by reading answers.
* **Fix the rule before the run.** Each training had a written success criterion. That is why the exam syllabus is reported here as a failure and not by its 98.6 %, and the varied practice as one although
  no test set got significantly worse.
* **Use enough test problems.** With 200 problems, GRPO and distillation looked equal. With 1,000, GRPO was clearly
  ahead. Even greedy decoding changed by up to 4 points when the same 200 problems were run again.
* **Check the limits of the test.** A limit of 1,536 tokens cut off long answers. Measured again with more room, one number of version 1 rose from
  2.3 to 4.3 %, and the finding that the model "cannot combine skills" turned out to hold only for the three combinations tested at the time.
* **Look for cheating when a result is too good.** For every right program of version 2 the inputs were changed one by one, to see whether the output follows. It does;
  11 right answers of one type were luck, not method.

## Set-up

One RTX 5080 with 16 GB. Qwen3 models, LoRA, TRL for training, vLLM for sampling; model-written programs run in a sandbox without network or
file access. Version 1 took about 13 GPU hours, the two trainings of version 2 about 6, after about 8 for the intermediate text model. The final
model runs behind an MCP server whose tools say how many samples agree and warn that this is not a verification.

## Limits of this study

One student model, one data generator and one training run per method. The generated problems have a few phrasings per type and every value given; the pairs
and chains come from the same generator as the training data. The seven new pairs and four held-out types differ a lot from each other, so the averages depend on each of them.

## What I would try next

A larger student. More ways of asking in training have been tried and helped little at this size. On real questions the untrained 4B and 8B models are far ahead of everything done to the 1.7B model, which suggests that knowledge is a
bottleneck as well. Worked solutions that derive a result step by step, instead of naming the formula, would be the second thing to test.

Details, version 2: [real questions and combined problems](../reports/v2_stage1_baselines.md), [training on combinations](../reports/v2_stage2_composed.md),
[code](../reports/v2_stage4_code.md), [exam syllabus](../reports/v2_stage5_syllabus.md), [release](../reports/v2_stage6_release.md),
[other question forms](../reports/v2_stage7_question_forms.md), [varied practice](../reports/v2_stage8_varied_practice.md). Version 1:
[final table](../reports/final_table.md), [distillation](../reports/stage2_distillation.md), [GRPO](../reports/stage3_grpo.md),
[comparison](../reports/stage4_rl.md), [serving](../reports/stage5_serving.md).
