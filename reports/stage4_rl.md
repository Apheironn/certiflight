# Stage 4: the four-way table (base, distillation, GRPO, both)

21 December 2026. Student Qwen3-1.7B, non-thinking, prompts `p2`. New in stage 4: **GRPO-only** (`checkpoints/grpo-base-v1`),
GRPO from the base model with the same settings as GRPO v1 (`reports/stage3_grpo.md`).
Evaluation as in stages 1–3: CoT, greedy, first 200 items of `test_id` and `test_ood`.

> **Superseded on two points by the 1,000-item evaluation (`reports/final_table.md`).** GRPO alone is *better* than
> distillation, 64.2 against 55.9 % on `test_id` (+8.3, CI 4.9 to 11.3), not equal; and GRPO alone also moves
> `euler_buckling_tube` slightly (5.6 %). The 200-item results below are kept as measured.

## Main result

| Model | test_id (95 % CI) | Canonical | Mixed | test_ood (95 % CI) | pass@1 / @4 / @8 (id) | GPU time |
|---|---|---|---|---|---|---|
| 1.7B base | 18.5 (13.5–24.0) | 25.0 | 9.5 | 0.5 (0.0–1.5) | 16.6 / 29.8 / 37.0 | – |
| Distillation (SFT v1) | 58.5 (51.5–65.0) | 64.7 | 50.0 | 2.0 (0.5–4.0) | 55.4 / 74.0 / 79.0 | 6.5 h |
| GRPO only | 60.0 (53.0–67.0) | 63.8 | 54.8 | 2.0 (0.5–4.0) | 59.5 / 69.2 / 72.0 | 7.0 h |
| **Distillation + GRPO** | **71.0 (64.5–77.5)** | **81.0** | **57.1** | **8.0 (4.5–12.0)** | **72.1 / 81.4 / 83.5** | 12.8 h |
| Qwen3-4B base (target) | 39.0 (32.5–46.0) | 42.2 | 34.5 | 8.5 (4.5–12.5) | | – |
| Qwen3-8B-FP8 (teacher) | 41.0 (34.0–47.5) | 46.6 | 33.3 | 13.5 (9.0–18.0) | | – |

GPU time on the RTX 5080. Distillation counts teacher stage A (98 min), teacher stage B (258 min) and SFT (36 min).
Pass@k uses 8 samples at temperature 0.7, top_p 0.8, top_k 20.

Paired bootstrap on the same items, GRPO-only minus the other model (points, 95 % CI; newly right / newly wrong items):

| vs | test_id | test_ood |
|---|---|---|
| 1.7B base | +41.5 (34.5 to 49.0); 86 / 3 | +1.5 (−0.5 to 4.0) |
| Distillation | +1.5 (−5.5 to 8.5); 25 / 22 | 0.0 (−3.0 to 3.0) |
| Distillation + GRPO | −11.0 (−18.5 to −3.5); 19 / 41 | −6.0 (−10.5 to −2.0) |
| 4B base | +21.0 (12.5 to 28.5) | −6.5 (−11.0 to −2.5) |

1. **GRPO alone is as good as distillation, without a teacher.** 60.0 against 58.5 % is no measurable difference,
   for about the same GPU time. Both beat the 4B target by about 20 points in distribution.
2. **The two add up.** Distillation followed by GRPO is 11–12.5 points better than either alone, and the difference is
   significant against both. This is the best student.
3. **Neither method alone transfers to held-out templates** (both 2.0 %). Only the combination moves `test_ood`, and
   only through one template (`euler_buckling_tube`, see stage 3). No 1.7B student beats the 4B or 8B base models there.
4. The two single methods fail differently. Distillation keeps more variety (pass@8 79.0 against 72.0 %); GRPO-only
   picks its best answer more often (pass@1 59.5 against 55.4 %) and handles mixed units better (54.8 against 50.0 %).

## Where the methods differ

Correct out of 8, greedy, `test_id`; training accuracy of the GRPO-only run at temperature 1 in its first and last
50 steps (about 250 samples each). Templates where the four models agree closely are left out.

| Template | Base | Distillation | GRPO only | Both | GRPO-only train % (first → last) |
|---|---|---|---|---|---|
| isa_density | 0 | 2 | 0 | 5 | 0 → 16 |
| reynolds_number | 0 | 0 | 1 | 5 | 1 → 32 |
| lift_coefficient_cruise | 0 | 2 | 3 | 6 | 1 → 19 |
| max_lift_to_drag | 0 | 6 | 4 | 8 | 1 → 52 |
| drag_level_flight | 1 | 2 | 2 | 5 | 8 → 37 |
| isa_pressure | 0 | 2 | 4 | 6 | 4 → 33 |
| level_turn_rate | 0 | 8 | 6 | 8 | 28 → 98 |
| stall_speed | 0 | 2 | 7 | 6 | 8 → 81 |
| simply_supported_bending_stress | 1 | 4 | 7 | 4 | 27 → 67 |
| bolt_shear_stress | 1 | 5 | 5 | 8 | 26 → 88 |
| breguet_jet_range, jet_endurance, breguet_prop_range | 0 | 0–1 | 0 | 0–1 | 0 → 0 |

* **GRPO needs a start.** Where the base model almost never gets a right sample (the ISA templates, Reynolds number,
  lift coefficient, max L/D), GRPO-only learns slowly from the few right samples it finds; the ISA templates,
  Reynolds number and lift coefficient are still below 35 % in training after 415 steps. Distillation gives these templates a method, and GRPO then sharpens it: the combination
  is best on all of them.
* GRPO-only learned the Breguet and endurance templates no better than distillation: almost no right samples, no signal.
* Where the base model already has some right samples in training (stall speed 8 %, bending stress 27 %), GRPO alone can match or beat the
  distilled student.

## Training of the GRPO-only run

Same settings as GRPO v1: 16 questions × 8 samples per step, temperature 1.0, LoRA r 32, learning rate 5e-5, beta 0,
the same 14,000 unseen `train` questions. **The 7-hour limit stopped the run at step 415 of 450** (421.8 min): answers
grew longer than in GRPO v1, so steps took about 60 s instead of 50 s. GPU peak 15.9 GB.

| Steps | 1–50 | 51–100 | 101–150 | 151–200 | 201–250 | 251–300 | 301–350 | 351–400 | 401–415 |
|---|---|---|---|---|---|---|---|---|---|
| Train accuracy (temperature 1) % | 24.2 | 38.7 | 45.1 | 50.9 | 52.1 | 59.7 | 58.6 | 61.3 | 64.4 |
| Groups all wrong % | 49 | 39 | 37 | 30 | 29 | 24 | 26 | 23 | 24 |
| Groups with right and wrong samples % | 47 | 48 | 40 | 44 | 44 | 43 | 40 | 39 | 34 |
| Entropy | 0.14 | 0.14 | 0.11 | 0.11 | 0.11 | 0.10 | 0.10 | 0.10 | 0.08 |
| Completion tokens | 728 | 795 | 767 | 785 | 764 | 739 | 812 | 896 | 867 |

Greedy accuracy on 200 `val` items:

| Step | 0 | 25 | 50 | 75 | 100 | 150 | 200 | 250 | 300 | 350 | 400 | 415 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| val % | 20.0 | 33.5 | 33.0 | 46.0 | 46.5 | 49.5 | 52.5 | 60.5 | 62.5 | 62.5 | 66.0 | 63.5 |

Unlike GRPO v1, which gained most in its first 100 steps, the GRPO-only run climbs steadily and is still rising slowly
at the end. More steps would probably add a few points, but at 7 hours per run that was not tried.
The logprob gap between vLLM and the trained model stayed at 0.007–0.009 per token.

## Errors and length

The 80 wrong `test_id` answers by size of the error, against the other students:

| | no answer | within 5 % | 5–30 % | off by a power of ten | more than 30 % |
|---|---|---|---|---|---|
| Distillation (83 wrong) | 7 | 20 | 7 | 15 | 34 |
| GRPO only (80 wrong) | 5 | 17 | 12 | 7 | 39 |
| Both (58 wrong) | 2 | 22 | 0 | 8 | 26 |

* GRPO-only answers are the longest: 866 tokens per `test_id` answer (distillation 665, both 710) and 1,170 on
  `test_ood`, where **21 % are cut at the 1,536-token limit** (distillation 11.5 %, both 5.5 %). A truncated
  `euler_buckling_tube` answer read goes in circles converting ksi times in⁴ to kN.
* A wrong `isa_density` answer read has the right ISA density in kg/m³ and fails in the conversion to slug/ft³.

## Reward hacking audit

No sign of it, but one format habit grew.

* **Repeated answer line.** In the last 50 steps, 512 of 6,400 samples (8 %) end with a second `ANSWER` line, often
  under a heading such as "Final Line (as requested)". In 1–50 steps there were 85. In 430 of the 512 both lines are
  identical; in the rest they differ only in format (a bold `**ANSWER:**` line read as `**`, scientific notation, a
  dropped unit). In 18 the numbers differ; in the 8 of these read, none is a second, different guess. These samples are
  right less often than the rest (45 against 64 %), so the habit does not pay; the grader reads only the last line.
  Greedy evaluation shows it once in 400 answers.
* No short or bare answers: no sample under 150 tokens in steps 200–249 or 365–414.
* Answers grew from 728 to about 870 tokens, while truncation in training stayed at 1–2 %. Some length drift, but
  small.
* The right samples read (two `glide_range` answers with a repeated line) are complete solutions.

## Conclusions for the project

* For this task, **GRPO with a verifier reward can replace a teacher**: the same in-distribution accuracy as
  distillation from an 8B model, for the same GPU time, with no larger model involved.
* **Use both.** Distillation gives the method for problem types the student never solves alone; GRPO then raises
  accuracy on every type that gives it signal. The combination is the model for stage 5 (`checkpoints/grpo-v1`).
* Transfer to held-out templates stays the weak point for every 1.7B variant.

## Next

1. Full 1,000-item evaluation of base, 4B, 8B and the three students for the final table.
2. Stage 5: quantise and serve `checkpoints/grpo-v1/merged`, MCP tool.
3. Optional ablations if time allows: a reward for precision (near misses are the largest error group of the best
   model); more samples or a curriculum for Breguet and endurance; a longer GRPO-only run.
