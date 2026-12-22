# Stage 3: GRPO with the verifier as reward

21 December 2026. Start: SFT v1 (`checkpoints/sft-v1/merged`). Result: `checkpoints/grpo-v1` (step 450).
Data: `train` questions 6,000–19,999, none of which was used for distillation. Prompts `p2`.
Evaluation as in stages 1 and 2: CoT, non-thinking, greedy, first 200 items.

## Result

| Model | test_id (95 % CI) | Canonical | Mixed | test_ood (95 % CI) | Tokens/sample (id) |
|---|---|---|---|---|---|
| Qwen3-1.7B base | 18.5 (13.5–24.0) | 25.0 | 9.5 | 0.5 (0.0–1.5) | 658 |
| Qwen3-4B base (target) | 39.0 (32.5–46.0) | 42.2 | 34.5 | 8.5 (4.5–12.5) | 570 |
| Qwen3-8B-FP8 (teacher) | 41.0 (34.0–47.5) | 46.6 | 33.3 | 13.5 (9.0–18.0) | 618 |
| SFT v1 (1.7B) | 58.5 (51.5–65.0) | 64.7 | 50.0 | 2.0 (0.5–4.0) | 665 |
| **SFT v1 + GRPO v1 (1.7B)** | **71.0 (64.5–77.5)** | **81.0** | **57.1** | **8.0 (4.5–12.0)** | 710 |

Paired bootstrap on the same items, GRPO v1 minus the other model (points, 95 % CI):

| vs | test_id | test_ood |
|---|---|---|
| SFT v1 | +12.5 (5.5 to 20.0) | +6.0 (2.0 to 10.5) |
| 1.7B base | +52.5 (45.0 to 60.0) | +7.5 (3.5 to 11.5) |
| 4B base | +32.0 (23.5 to 40.0) | −0.5 (−6.5 to 5.0) |
| 8B teacher, non-thinking | +30.0 (22.5 to 38.5) | −5.5 (−11.0 to 0.5) |

Against SFT v1 on `test_id`, 41 items are newly right and 16 newly wrong (exact McNemar p = 0.001).
On `test_ood` the numbers are 16 and 4.

1. **GRPO adds 12.5 points in distribution on top of distillation.** The 1.7B student is now 32 points above
   the 4B target. The stage 3 exit criterion is met: `val` accuracy rises together with the reward (below).
2. **On held-out templates the student now matches the 4B model**, but the whole gain comes from one template:
   `euler_buckling_tube` goes from 0 to 13 of 50 (`novel_formula`: 0 → 26 %). Composition items stay at 2.0 %
   (SFT 2.7 %). The other three held-out templates do not move. This is a narrow gain, not general transfer.
3. Easy and canonical-unit items gain most: difficulty 1 goes from 73.5 to 93.9 %, canonical units from 64.7 to
   81.0 %. Mixed units gain 7 points, so the gap between the two grows to 24 points.

Sampling (8 samples, temperature 0.7, top_p 0.8, top_k 20), pass@1 / @4 / @8 on `test_id`:
SFT v1 55.4 / 74.0 / 79.0, GRPO v1 **72.1 / 81.4 / 83.5**. pass@1 rises by 17 points and pass@8 by 4.5. Most
of the gain is the model picking its best answer more often, but it also solves a few items SFT never solved.

## Training

| Setting | Value |
|---|---|
| Algorithm | TRL 1.20 `GRPOTrainer`, `dapo` loss, group-normalised rewards, beta 0 (no KL term) |
| Rollouts | 16 questions × 8 samples per step, temperature 1.0, at most 1,536 new tokens |
| Generation | separate vLLM 0.35 server with LoRA; the adapter is reloaded under a new name every step |
| Policy | LoRA r 32, alpha 64, all linear layers, learning rate 5e-5 constant after 10 warm-up steps |
| Reward | 1 if the verifier accepts the last `ANSWER` line; −0.2 if unreadable; −0.1 if the unit is missing |
| Length | 450 steps, 57,600 samples on 7,200 questions; 61 steps in the trial, 389 in the main run |
| Time | 380 min on the RTX 5080 (51 + 329), about 50 s per step; GPU peak 15.9 of 16.3 GB |

Rollouts come from vLLM and the loss from the trained model. The mean difference in log-probability between the
two stayed at 0.005 per token, so no importance-sampling correction was needed. The clipped ratio stayed at 0.

Averages over 50-step windows:

| Steps | 1–50 | 51–100 | 101–150 | 151–200 | 201–250 | 251–300 | 301–350 | 351–400 | 401–450 |
|---|---|---|---|---|---|---|---|---|---|
| Train accuracy (temperature 1) % | 48.5 | 62.3 | 64.6 | 67.9 | 68.0 | 72.7 | 70.5 | 71.5 | 73.3 |
| Groups with right and wrong samples % | 60 | 59 | 50 | 51 | 46 | 42 | 45 | 42 | 41 |
| Groups all wrong % | 22 | 14 | 15 | 12 | 15 | 11 | 13 | 13 | 12 |
| Entropy | 0.13 | 0.10 | 0.09 | 0.07 | 0.07 | 0.06 | 0.06 | 0.06 | 0.06 |
| Completion tokens | 654 | 638 | 639 | 647 | 681 | 639 | 708 | 687 | 732 |

Greedy accuracy on 200 `val` items during training:

| Step | 0 | 25 | 50 | 75 | 100 | 150 | 200 | 250 | 300 | 325 | 350 | 400 | 450 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| val % | 55.5 | 60.0 | 67.5 | 71.0 | 72.5 | 65.5 | 72.0 | 71.0 | 71.0 | 77.0 | 78.0 | 75.0 | 78.0 |

Most of the gain comes in the first 100 steps. After that, `val` moves within about ±4 points around a slow rise.
Training was not stopped by the time limit; the last checkpoint is used and no checkpoint was picked on `val`.

The learning signal shrinks: only 41 % of groups had both right and wrong samples at the end (60 % at the start),
and entropy halved. A longer run at the same settings would gain little.

## By template

Correct out of 8, greedy, `test_id`. With 8 items per template these numbers are only indicative, so the
training accuracy at temperature 1 (first 50 against last 50 steps, about 250 samples each) is given as well.

| Template | SFT v1 | GRPO v1 | Train % steps 0–49 | Train % steps 400–449 |
|---|---|---|---|---|
| reynolds_number | 0 | 5 | 10 | 61 |
| stall_speed | 2 | 6 | 35 | 88 |
| lift_coefficient_cruise | 2 | 6 | 9 | 57 |
| isa_pressure | 2 | 6 | 34 | 72 |
| isa_density | 2 | 5 | 26 | 67 |
| drag_level_flight | 2 | 5 | 15 | 66 |
| max_lift_to_drag | 6 | 8 | 37 | 92 |
| bolt_shear_stress | 5 | 8 | 69 | 95 |
| cantilever_tip_deflection | 4 | 5 | 28 | 66 |
| simply_supported_bending_stress | 4 | 4 | 60 | 76 |
| thermal_stress | 6 | 7 | 63 | 86 |
| mach_to_tas | 7 | 8 | 72 | 94 |
| rod_elongation | 6 | 3 | 42 | 62 |
| rocket_delta_v | 7 | 6 | 75 | 78 |
| propellant_for_delta_v | 8 | 6 | 86 | 94 |
| 7 others (glide, turns, speed of sound, dynamic pressure, hoop stress, climb) | 6–8 | 6–8 | 69–98 | 64–100 |
| jet_endurance | 0 | 1 | 3 | 9 |
| breguet_prop_range | 1 | 1 | 3 | 18 |
| breguet_jet_range | 0 | 0 | 0 | 0 |

* The templates the teacher rarely solved (`reynolds_number`, `lift_coefficient_cruise`, `isa_*`) gain most. A few
  right samples per group were enough for GRPO to pick up the method that distillation had barely seen.
* **`breguet_jet_range` gives almost no signal** (11 right samples of 2,296 in the whole run, none in the first or last
  50 steps), and `jet_endurance` almost
  none. GRPO cannot learn a template where a right sample is this rare. `breguet_prop_range` starts to move (3 → 18 %).
* `rod_elongation`, `rocket_delta_v` and `propellant_for_delta_v` lose items on the test, but their training
  accuracy rises. The three `rod_elongation` errors read are a Young's modulus left in ksi and a rounding miss
  of 1.2 % (tolerance 1 %). This is most likely noise from 8 items, not forgetting.

## Error analysis

The 58 wrong `test_id` answers by size of the error (SFT v1 had 83):

| | no answer | within 5 % | 5–30 % | off by a power of ten | more than 30 % |
|---|---|---|---|---|---|
| SFT v1 | 7 | 20 | 7 | 15 | 34 |
| GRPO v1 | 2 | 22 | 0 | 8 | 26 |

* Answers cut at the token limit fell from 3.5 to 1.0 % on `test_id` and from 11.5 to 5.5 % on `test_ood`.
* Near misses (within 5 % but outside the 1 % tolerance) did not fall. They come from rounding too early, as in stage 2.
  This is now the largest group of in-distribution errors that the reward could still fix.
* The eight power-of-ten errors are in bending stress (3), jet endurance (2), climb, cantilever and hoop stress.
* `test_ood`: two of the right `euler_buckling_tube` answers were read. Both compute the tube's second moment of area
  from the outer and inner radius and then apply Euler's formula correctly, with ksi converted to Pa. The SFT sample read in stage 2
  used a solid section. A wrong one has the right method and a slip in the area moment.

## Reward hacking audit

No sign of it.

* Samples with more than one `ANSWER` line: 1, 0 and 2 of 6,400 in steps 0–49, 200–249 and 400–449. The grader
  reads only the last line, so this would not pay anyway.
* Samples with no readable `ANSWER` line (mostly cut at the token limit) fell from 161 to 59 per 6,400. Bare one-line answers (no working), which came from
  96 distillation targets, disappeared within the trial (111 in its first 10 steps, 0 in its last 10).
* Length grew slowly from 654 to 732 tokens; truncated samples stayed at 1–2 %.
* High-reward samples read: 4 in the trial and 2 from the last five steps (`lift_coefficient_cruise`,
  `reynolds_number`). All are full solutions with the right physics: ISA density from temperature and pressure,
  Sutherland's law for viscosity, then the target formula. The late samples compute fractional powers through ln
  and exp, which the SFT samples in stage 2 did not do.

## Engineering notes

* With only 16 GB, the vLLM server takes 45 % of the GPU (KV cache for about 25,000 tokens) and training takes
  the rest. Nothing else may use the GPU during a run.
* vLLM keeps prefix-cache entries for an adapter reloaded under the same name, so each step loads the adapter
  under a new name and path and unloads the old one.
* Resuming from a checkpoint works: the learning rate schedule continues and no question is repeated.

## Next

1. GRPO-only run from the 1.7B base model with the same settings, for the four-way table (about 6 h).
2. Full 1,000-item evaluation of the base models and all students for the final table.
3. Possible ablations for stage 4: reward for precision (to cut near misses); more samples per group or a curriculum for
   the Breguet and endurance templates, where no sample is right.
