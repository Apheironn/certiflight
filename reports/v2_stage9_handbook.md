# Version 2: a formula handbook in the prompt (H1, step 1)

29 December 2026. The released model (V3b, `Certiflight-1.7B-code`) knows the formulas of its 25 trained question types and little else. Idea: put the right pages of a formula handbook in front of
the question, so that the model has to read a formula and not to recall it. The rules were fixed before the book was written. **Step 1 missed its goal: the pages help, but the model solves only 39 % of the
new question types with them, and 50 % was required. The exam questions were not used.**

## The handbook

300 entries (`src/certiflight/handbook.jsonl`, SHA-256 `d56007c8…`): name, formulas in textbook form, symbols with units, conditions.

* **Written by separate Claude sessions from the topic lists of the official GATE syllabi**, not from questions. They were given no exam question and nothing from this repository. One leak has to be stated: the
  tool shows every session the project notes, which name the exam and a few formula types the model is weak at. Two of the three writers reported this and said they did not use it.
* Every entry was checked by another session: all by hand, 229 of 300 also numerically. **No wrong formula was found; the text of 7 entries was corrected** because it could mislead. Eleven formulas are also
  compared with our own question generators in `tests/test_handbook.py`.
* The entries needed for each question type were assigned after the book was finished, and the book was not changed for it. All 134 question types of this test have their formulas in the book.

## The test

Four entries stand before each question: the needed ones and wrong ones of the same topic, in random order. The prompt itself is unchanged. The model does not have to search, so this is the easy case. Answers are programs,
greedy, at most 4,096 tokens, no failed requests. A trial on 50 training questions showed no mistake in the setup.

| Set | V3b, no book | V3b, book | Required | Verdict |
|---|---:|---:|---:|---|
| New types, `val_new` (500) | 21.3 | **38.8** (34.6 to 43.2) | 50 | **failed** |
| Two-step problems from new types, `val_hard` (300) | 12.0 | **18.7** (14.3 to 23.0) | 25 | **failed** |
| Trained types with four irrelevant entries, `val` (500) | 99.2 | 94.2 (92.0 to 96.2) | 94.2 | met, exactly at the limit |

| With the same entries | New types: no book, book | Two-step: no book, book |
|---|---:|---:|
| Untrained Qwen3-1.7B | 22.1, 39.2 | 4.3, 11.0 |
| V3b | 21.3, 38.8 | 12.0, 18.7 |
| Untrained Qwen3-8B | 58.9, 73.6 | 48.0, 52.0 |

The numbers without the book are older runs on the same questions: 4 samples at temperature 0.7 for the new types, greedy for the others, at most 3,072 tokens for the first two sets.

## What it means

* **The book helps every model on new types, by 15 to 17 points.** On two-step problems it helps the two small models by about 7 points; for the 8B the gain is not significant (+4.0, -3.0 to +10.3).
* **Our training did not make the model a better reader.** With the same pages V3b and the untrained 1.7B are equal on new types (38.8 and 39.2; difference -0.4, -5.4 to +4.6). On two-step problems V3b is ahead
  (+7.7, 2.3 to 12.7).
* **Knowing the formula is less than half of the task.** With the right page in the prompt V3b still fails on 61 % of the new types. Of the 128 types, 36 are solved in at least three of four questions and 45 never.
* **What goes wrong**, from reading about 50 wrong answers:
  * a formula from memory instead of the one on the page (oblique and normal shocks, thin plates in supersonic flow with `1 - M**2` under the root);
  * the right line copied with a mistake, or the wrong line of the right entry (cylinder instead of sphere, load factor without the 1);
  * nothing done with an entry that has to be rearranged or applied twice (altitude from the orbital period, bars that share a load);
  * units, above all `km³/s²` turned into `m³/s²` with 10⁶ instead of 10⁹, which breaks many orbit questions;
  * 8 % of the answers on new types and 16 % on two-step problems run into the token limit.
* **Irrelevant pages disturb the trained types a little.** 26 of 500 answers were lost and 1 gained, 10 of them for the range of propeller aircraft.

## Decision

By the rule of `PLAN_V2.md` section 10, steps 2 (search) and 3 (exam) are not run with this model. The rule leaves two ways: end here, or one training that practises reading entries (step 1b), judged on 40 question
types that never appear in it. That is the owner's decision. V3b stays the released model. (It was run on the same day: `v2_stage10_reading_practice.md`.)

## Limits

* The wrong entries come from the same topic, but the right ones are always present. With a real search the results would be lower.
* The questions come from our own generators, in their wording. Nothing here says how the book would do on exam questions.
* Which entries a type needs was decided by the session that also built the question types.
* The handbook, its tools and the notes with the rules are not part of the public repository.
