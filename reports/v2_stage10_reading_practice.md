# Version 2: practice in reading the handbook (H1, step 1b)

29 December 2026. In step 1 (`v2_stage9_handbook.md`) the released model V3b solved only 39 % of new question types although the right handbook pages stood in the prompt. Step 1b is one reinforcement learning
run that practises reading such pages, judged on 40 question types that never appear in it. The rule was written before the training.

**The practice worked, and the step still failed. On the 40 unseen types the model went from 35.3 to 53.2 % with the pages (50 required). But the rule also protects the older skills, and one of them fell too far:
`test_ood`, without pages, from 34.3 to 24.2 % (at most 5 points allowed). By the rule the exam questions are not used, V3b stays the released model, and the project ends.**

## The training

* Start: V3b. GRPO with the verifier as reward, as in all earlier runs. 274 steps in 6.9 hours on one RTX 5080, ended by the time limit fixed before; the last step is the model.
* Questions: 40 % made by a program from the formulas of the book itself, 35 % from 88 of the 128 syllabus types, 25 % old questions without pages (composed and trained types).
* The 40 held types were drawn at random within each topic. No question was made from the 46 entries they need, and the 23 entries that only they need were never shown.
* Checks during the training (100 questions each, with pages): practised types 43 to 74 %, questions from the book 70 to 93 %, composed questions without pages 100 % before and after.

## The rule and the result

Greedy, at most 4,096 tokens, no failed requests. Differences are paired, with 95 % intervals.

| Criterion | V3b | After the practice | Difference | Required | Verdict |
|---|---:|---:|---:|---|---|
| 40 held types with pages (312) | 35.3 | **53.2** (47.8 to 58.7) | +17.9 (+12.5 to +23.4) | at least 50, gain above 0 | met |
| Guard `test_id` (1,000) | 98.1 | 97.2 | -0.9 (-2.0 to +0.2) | at most 5 lower | met |
| Guard `test_comp_new` (1,000) | 67.2 | 65.9 | -1.3 (-3.7 to +1.0) | at most 5 lower | met |
| Guard `test_comp_deep` (1,000) | 84.6 | 80.9 | -3.7 (-6.3 to -1.1) | at most 5 lower | met |
| Guard `test_ood` (1,000) | 34.3 | **24.2** | **-10.1** (-13.3 to -7.0) | at most 5 lower | **failed** |

The guard sets are asked without pages. The 312 questions belong to only 40 types: if the types are resampled instead of the questions, the intervals are 40.8 to 65.4 % and +10.3 to +26.5 points. The gain is
safe, the 50 % is not.

Reported next to the rule, with pages:

| Set | V3b | After the practice | Untrained 8B |
|---|---:|---:|---:|
| `val_new`, all 128 new types (500) | 38.8 | 69.6 | 73.6 |
| of these the 40 held types (156) | 32.7 | 51.3 | 59.0 |
| of these the 88 practised types (344) | 41.6 | 77.9 | 80.2 |
| `val_hard`, two-step problems (300) | 18.7 | 28.3 | 52.0 |
| `val`, trained types with four irrelevant pages (500) | 94.2 | **87.6** | |

## What it means

* **Reading can be trained, and it carries over to new formulas.** The 18 held types whose pages were never shown rose at least as much as the others (28.6 to 52.1 %, the other 22 types 40.7 to 54.1 %). Without pages
  the 40 types hardly moved (18.3 to 22.1 %), so the gain comes from the pages.
* **It is uneven.** 14 of the 40 types are at 85 % or more, 8 stay at 0 (17 before): expansion fan, temperature and speed behind a normal shock, Mach cone distance, fuel-air ratio, degree of
  reaction, gust load factor and solid propellant burn time.
* **What still goes wrong**, from 22 wrong answers: a formula from memory instead of the page, the wrong line of the page, a factor left out (inlet temperature, Mach number), a quantity of the page misread (altitude
  used as orbit radius), an equation that must be solved by iteration, and unit factors.
* **The price is paid in old skills without pages.** Most of the loss in `test_ood` is one type, the jet range at a given Mach number (86.4 to 52.0 %): 93 of its 120 wrong programs leave out the speed
  (15 of 34 with V3b).
  Tube buckling fell from 24.4 to 11.2 %, cabin pressure rose from 22.0 to 29.2 %.
* **Irrelevant pages now disturb more, not less**: 87.6 % on trained types; V3b has 94.2 % with them and 99.2 % without pages. 15 % of the practice questions about new types had only wrong pages; questions of the trained types never had any.
* **Two-step problems stay weak** (28.3 %; the untrained 8B has 52.0 %).
* No reward hacking was found: every right answer comes from a program that calculates, and the 8 right answers that were read use the formula of the page.

## Decision

One guard failed, so steps 2 (search) and 3 (exam) are not run. The guard was written to protect a released model, and one can argue that it says little about a system that always has the book. That argument came
only after the result was known, so it does not change the rule. V3b stays the released model.

## Limits

* The right pages were always in the prompt. A real search would find fewer of them.
* All questions come from our own generators. **Nothing here says that the model would do better on real exam questions.**
* One training with one seed. A mixture with more old questions, or with wrong pages in front of the old types, might avoid the loss; that was not tried.
* The handbook, its tools and the notes with the rules are not part of the public repository.
