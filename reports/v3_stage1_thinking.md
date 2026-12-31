# Version 3: thinking on and broad real questions, first training

30 December 2026. Start: the untrained Qwen3-1.7B, trained with GRPO and its thinking mode on, on questions drawn from 1,805 real ones with one numeric answer from [WebInstruct-verified](https://huggingface.co/datasets/TIGER-Lab/WebInstruct-verified). Goal, fixed before: beat the untrained model on an exam
of 1,155 questions from [SuperGPQA](https://huggingface.co/datasets/m-a-p/SuperGPQA). When this was written the exam had **not** been used; all numbers here come from the two sets that may guide choices.

**The training failed. No saved state of it beats the untrained model: the best one is 4.0 points lower (95 % interval -6.8 to -1.3), and after step 60 the model collapsed completely.
The training taught the model to think shorter, not better.**

## Thinking mode of the untrained model

`dev`, 307 questions of the exam sources: 18.9 % without thinking (1 sample), 24.1 % with it (2 samples). A first run with one sample gave 24.8. This gain is the work of Qwen.

## The saved states against the untrained model

With thinking, 2 samples per question, the sampling settings and limits of the exam, no failed requests. `val_web`: 300 held-out questions of the training source. Differences are paired, over both sets (607 questions).

| Model | `val_web` | `dev` | Both | Difference, 95 % interval | Unfinished | Tokens per answer (`val_web` / `dev`) |
|---|---:|---:|---:|---|---:|---:|
| Untrained | **61.3** | **24.1** | **42.5** | | 6.8 | 6,643 / 9,678 |
| Step 10 | 51.8 | 19.9 | 35.7 | -6.8 (-9.3 to -4.3) | 0.3 | 2,173 / 5,551 |
| Step 20 | 45.7 | 19.4 | 32.4 | -10.1 (-13.1 to -7.2) | 0.0 | 851 / 2,455 |
| Step 30 | 51.2 | 19.5 | 35.2 | -7.3 (-10.1 to -4.6) | 0.1 | 923 / 2,480 |
| Step 40 | 51.5 | 19.5 | 35.3 | -7.2 (-10.0 to -4.4) | 0.0 | 1,203 / 2,807 |
| Step 50 | 56.0 | 21.3 | 38.5 | -4.0 (-6.8 to -1.3) | 0.5 | 2,079 / 4,805 |
| Step 60 | 47.0 | 15.6 | 31.1 | -11.4 (-14.3 to -8.6) | 1.8 | 1,737 / 4,385 |

Step 90, the last one, was not measured: 87 % of its last practice answers were "12.4 kN" and none was right.

On the 66 questions where the untrained model left an answer unfinished, the trained states are up to 8 points better. On the other 541 they are 5 to 13 points worse. Shorter thinking costs more than it saves.

## What went wrong

1. **The reward punished length.** In groups with right and wrong answers of the first five steps, 83 % of the wrong ones were wrong only because they reached the limit of 8,192 tokens. So the clearest signal was "be shorter".
   Among finished answers, right and wrong ones were equally long. Within 16 steps the answers fell from about 6,000 to 830 tokens, and the accuracy on new questions fell with them.
2. **The learning rate was twice that of the earlier runs**, because few steps fit into 8 hours. The gradient norm grew from 0.1 to 0.9 and the entropy fell from 0.27 to 0.05. We suspect it, but have not tested it alone.
3. **Nobody watched.** The checks during the training were switched off to save time. A check at step 10 with the answer limit of the exam would have shown the loss
   (with the limit of the training it would not: it also cuts off a third of the answers of the untrained model).
4. **The collapse ended in our own prompt:** "12.4 kN" is the example of the answer format.
5. A fault in our answer reading blocked the last step for 3.5 hours (thousands of spaces in one answer; corrected, with a test). The training itself took about 2.3 of the 5.9 hours.

## What this means for the rule

The goal (the trained model beats the untrained one on the exam) is not met by this run, and the exam was not spent on it: the model of the last step is worthless and no other state gives a reason to try.
The released model of version 2 (V3b) stays. One corrected training followed: `reports/v3_stage2_exam.md`.
