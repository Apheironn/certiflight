# Version 3: second training and the exam

31 December 2026. The rules (T1, T2, the choice of the saved state, one use of the exam) were fixed before the training. The first training is in `reports/v3_stage1_thinking.md`.
T1: the trained model beats the untrained one, both thinking, with the 95 % interval above 0. T2: the untrained model is better with thinking than without.

**T1 failed: on 1,155 new real questions our trained model has 28.3 %, the untrained one 28.7 % (difference -0.4, 95 % interval -2.2 to +1.4). The training neither helped nor harmed.
T2 is met: the thinking mode brings 10.2 points (7.8 to 12.7). That is the work of Qwen, not ours.**

## The exam

[SuperGPQA](https://huggingface.co/datasets/m-a-p/SuperGPQA): the field Aeronautical and Astronautical Science and Technology (119) and calculations in mechanics and thermal engineering (1,036). Up to 10 options, guessing gives about 10 %. Used once. Mean of 2 samples per question, no failed requests.

| Model | Aviation (119) | Neighbouring (1,036) | **All (1,155)** | Unfinished |
|---|---:|---:|---:|---:|
| Untrained Qwen3-1.7B, no thinking | 16.4 | 18.7 | 18.4 | 1.6 |
| **Untrained Qwen3-1.7B, thinking** | **24.4** | **29.2** | **28.7** | 8.0 |
| Trained (step 30), thinking | 23.5 | 28.9 | 28.3 | 7.6 |
| V3b, the released model (own prompt, 1 sample) | 5.0 | 3.5 | 3.6 | 12.8 |

| Paired difference, all questions | Points | 95 % interval | Better / worse questions |
|---|---:|---|---:|
| **T1:** trained minus untrained, both thinking | -0.4 | -2.2 to +1.4 | 163 / 168 |
| **T2:** untrained, thinking minus no thinking | +10.2 | +7.8 to +12.7 | 322 / 164 |

* On the aviation part alone the trained model is 0.8 lower (-6.7 to +5.0): no difference can be seen with 119 questions.
* Questions where the untrained model left an answer unfinished (146): trained +8.2. The other 1,009: -1.6 (-3.5 to +0.3). The first number is inflated, because the group was chosen by failures of the untrained model.
* The summary files of the runs show the first sample only (30.4 and 28.3); the table uses both.

**V3b.** Its 3.6 is mostly a failure of form: in 56 % of the answers it writes a number with a unit and not a letter. If every such number is matched to the nearest option (computed afterwards, not part of the rules), it has 8 to 9, still below the untrained
model without thinking (18.4). As on GATE, the released model is a specialist for its own kinds of problems and worse on broad questions.

**Fault of ours:** the first V3b run left the thinking mode on, for which V3b was not trained (4.3 %, `runs/*_v3exam-v3b`). It was found by reading the answers and repeated with the correct setting (`runs/*_v3exam-v3b-nothink`). This is the only repeated exam run and has no part in T1 or T2.

## The second training

GRPO from the untrained model, thinking on, 8 questions x 8 samples per step from a set of 1,805 real questions. Changed after the first failure: unfinished answers give no signal, learning rate 3e-5 instead of 1e-4, a check every 10 steps with an automatic stop. 51 steps in 7.8 h (time limit), so the model saw 408 of the questions once; the chosen state (step 30) saw 240.

| Step | 0 | 10 | 20 | 30 | 40 | 50 | 51 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Check, 150 questions, 1 sample | 60.7 | 62.0 | 66.0 | **66.0** | 60.7 | 53.3 | 58.0 |
| Tokens per answer | 6,663 | 6,137 | 5,889 | 6,880 | 8,341 | 10,305 | 10,235 |

* **The first failure turned around.** With no penalty for unfinished answers the thinking grew longer and longer; in the last step none of 64 practice answers finished within 8,192 tokens. The samples we read had found their result and checked it again until the limit.
  Probable cause (not tested alone): length had no price any more. A small penalty between "none" and "as bad as wrong" was not tried.
* **Step 30 was chosen by the rule.** On 457 questions without a part in that choice: 37.3 against 36.2, +1.1 (-1.4 to +3.7). Higher, so by the rule the exam was opened. Of the 5 points in the check, 2.3 remained on the same 150 questions with 2 samples and 0.3 on the 150 others: mostly luck of the choice.
* Our own older sets, trained model with thinking, 1 sample: `test_id` 51.5, `test_comp_new` 20.6 (V3b 98.1 and 67.2). The untrained model was not measured there with thinking, so this says nothing about the training.

## What can be concluded

* Three trainings aimed at real questions (V5 on GATE and both runs of version 3) brought no gain. About 50 steps with 408 questions on one 16 GB GPU, where one step takes 5 to 9 minutes, were not enough to improve a 1.7B model beyond what Qwen already trained into it.
  This does not show that it is impossible: published gains used 100,000 or more questions and larger models.
* By the rules fixed before there is no third run of this kind. The exam is used up: a later model measured on it must say so. V3b stays the released model.
