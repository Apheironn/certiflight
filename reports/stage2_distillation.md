# Stage 2: verifier-filtered distillation

18 December 2026. Student Qwen3-1.7B, teacher Qwen3-8B-FP8, data `v0`, prompts `p2`.
Evaluation as in stage 1: CoT, non-thinking, greedy, first 200 items (8 per template on `test_id`, 50 on `test_ood`).

## Result

| Model | test_id (95 % CI) | Canonical | Mixed | test_ood (95 % CI) | Tokens/sample (id) |
|---|---|---|---|---|---|
| Qwen3-1.7B base | 18.5 (13.5–24.0) | 25.0 | 9.5 | 0.5 (0.0–1.5) | 658 |
| Qwen3-4B base (target) | 39.0 (32.5–46.0) | 42.2 | 34.5 | 8.5 (4.5–12.5) | 570 |
| Qwen3-8B-FP8 (teacher) | 41.0 (34.0–47.5) | 46.6 | 33.3 | 13.5 (9.0–18.0) | 618 |
| **SFT v1 (1.7B)** | **58.5 (51.5–65.0)** | **64.7** | **50.0** | **2.0 (0.5–4.0)** | 665 |

Paired bootstrap on the same items, SFT v1 minus the other model (points, 95 % CI):

| vs | test_id | test_ood |
|---|---|---|
| 1.7B base | +40.0 (32.5 to 47.5) | +1.5 (−0.5 to 4.0) |
| 4B base | +19.5 (12.0 to 27.0) | −6.5 (−11.0 to −2.5) |
| 8B teacher, non-thinking | +17.5 (9.5 to 25.5) | −11.5 (−17.0 to −6.5) |

1. **The stage 2 exit criterion is met** and the 4B target is beaten in distribution, also with mixed units.
2. **The gain does not transfer.** On held-out templates there is no measurable improvement, and the student
   stays below the 4B and 8B models. Distillation taught the trained problem types, not general reasoning.
3. The student beats its teacher on `test_id`. The likely reason is the filter: it trains only on the verified
   part of up to four attempts per question. No ablation without the filter was run, so this is not proven.

Sampling (8 samples, temperature 0.7, top_p 0.8, top_k 20), pass@1 / @4 / @8 on `test_id`:
base 16.6 / 29.8 / 37.0, SFT v1 **55.4 / 74.0 / 79.0**. The gap of 24 points leaves signal for
GRPO: 105 of 200 items have both correct and wrong samples (base: 64).

No `test_id` or `test_ood` question (1,000 each) appears in `train`, and none of the 200 + 200 evaluated ones
appears in the distillation set (exact match).

## Data funnel

| Stage | Questions | Result |
|---|---|---|
| A: non-thinking, 4 samples | 6,000 | 44.7 % of samples correct |
| B: thinking, questions A never solved | 600 | 20.0 % correct |
| At least one verified solution | 3,914 (65.2 %) | 6,680 train / 232 val examples, at most 2 per question |

Only 118 of the 6,912 examples come from stage B.

## Training

LoRA r = 32, alpha = 64, 2 epochs, learning rate 2e-4 (cosine), effective batch 32, loss on the solution only.
418 steps, 36 min on the RTX 5080, 5.8 GB peak allocated memory, no example dropped for length.

| Step | 50 | 100 | 150 | 200 | 250 | 300 | 350 | 400 | end |
|---|---|---|---|---|---|---|---|---|---|
| val loss | 0.172 | 0.143 | 0.132 | 0.123 | 0.114 | 0.109 | 0.106 | 0.105 | 0.105 |

Validation loss is flat at the end and does not rise. Training loss falls from 0.22 to about 0.08–0.12; it
goes up and down with a fixed period because batches are grouped by length.

## Coverage and accuracy by template

Correct out of 8, greedy. With 8 items per template these numbers are only indicative.

| Template | Teacher coverage % | 1.7B | 4B | 8B | SFT v1 |
|---|---|---|---|---|---|
| jet_endurance | 4.5 | 0 | 0 | 0 | 0 |
| breguet_jet_range | 4.5 | 0 | 0 | 0 | 0 |
| breguet_prop_range | 9.6 | 0 | 0 | 0 | 1 |
| reynolds_number | 14.9 | 0 | 1 | 1 | 0 |
| lift_coefficient_cruise | 18.8 | 0 | 0 | 0 | 2 |
| isa_pressure | 27.8 | 0 | 0 | 0 | 2 |
| isa_density | 36.9 | 0 | 1 | 3 | 2 |
| max_lift_to_drag | 43.7 | 0 | 3 | 2 | 6 |
| stall_speed | 50.8 | 0 | 0 | 0 | 2 |
| drag_level_flight | 54.5 | 1 | 2 | 2 | 2 |
| cantilever_tip_deflection | 67.3 | 3 | 3 | 5 | 4 |
| rocket_delta_v | 84.3 | 5 | 4 | 5 | 7 |
| thermal_stress | 84.4 | 3 | 3 | 3 | 6 |
| rod_elongation | 84.9 | 1 | 3 | 2 | 6 |
| simply_supported_bending_stress | 85.0 | 1 | 6 | 3 | 4 |
| mach_to_tas | 88.8 | 2 | 6 | 6 | 7 |
| speed_of_sound | 90.8 | 2 | 6 | 4 | 8 |
| rate_of_climb | 92.4 | 0 | 0 | 6 | 6 |
| level_turn_rate | 92.8 | 0 | 5 | 3 | 8 |
| glide_range | 96.5 | 2 | 7 | 4 | 8 |
| dynamic_pressure | 98.3 | 4 | 6 | 6 | 7 |
| thin_wall_hoop_stress | 99.2 | 6 | 7 | 8 | 8 |
| level_turn_radius | 99.2 | 6 | 3 | 6 | 8 |
| bolt_shear_stress | 99.6 | 1 | 4 | 5 | 5 |
| propellant_for_delta_v | 100.0 | 0 | 8 | 8 | 8 |

Templates that the teacher rarely solves stay weak: the two jet Breguet templates and `reynolds_number` are at 0/8.

## Error analysis

All 83 wrong `test_id` answers of SFT v1 by size of the error:

| | no answer | within 5 % | 5–30 % | off by a power of ten | more than 30 % |
|---|---|---|---|---|---|
| SFT v1 | 7 | 20 | 7 | 15 | 34 |
| 1.7B base (163 wrong, incl. 2 unparseable) | 24 | 6 | 15 | 27 | 89 |

20 wrong answers were read (16 `test_id`, one per template; 4 `test_ood`, one per template):

* **In distribution, 12 of 16 have the right formula and fail in arithmetic or a conversion factor**: powers
  (0.973^5.11 given as 0.912, correct 0.869), slipped decimals (15,850 / 2.27e-4 = 6.99e6, correct 6.98e7), rounding
  too early, a wrong N-to-lbf factor. One mixes two gas constants in the ISA exponent. The other three are Breguet.
* **Held-out, all 4 fail in the set-up:** load factor ignored in the banked stall, a solid section instead of a
  tube in buckling, cabin pressure used without subtracting the outside pressure, and a loop on the Breguet units.
* No grading error was found in these samples.

## Breguet investigation

The teacher solves under 5 % of `breguet_jet_range` and `jet_endurance`, 9.6 % of `breguet_prop_range`.
**The questions and references are right; the teacher is wrong.**

* All 2,441 train references of the three templates match an independent calculation without pint (largest
  relative difference 2e-9), and every given value appears in its question. A regression test now covers this.
* Non-thinking errors in the samples read: V or L/D missing, ln(m0 / fuel) instead of ln(m0 / (m0 − fuel)),
  g or TSFC units mishandled.
* In thinking mode 178 of 191 answers were cut at the token limit. In the ones read, the model goes back and forth on
  whether g belongs in the equation when TSFC is per newton. Of the 13 that finished, 10 were correct.

No v2 data set is needed for correctness.

## Next

GRPO from SFT v1 (the better start: 58.5 vs 18.5 %, and more items with a correct sample to learn from).
Two limits to expect: templates with no correct sample give GRPO no signal, and the reward covers only trained
templates, so `test_ood` may not move. The full 1,000-item evaluation is still open for the final table.
