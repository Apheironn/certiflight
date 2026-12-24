# Final table: 1,000 items per split

21 December 2026. All models on the full `test_id` and `test_ood` (data `v0`), CoT, non-thinking, greedy, prompts `p2`,
at most 1,536 tokens, vLLM bf16 (8B: FP8). Runs: `runs/*_p2-full`. No request failed.
**This table replaces the 200-item tables of stages 1–4 wherever they differ.**

> Correction, 22 December 2026: measured again with 4,096 tokens, *GRPO only* reaches 4.3 % on `test_ood`, not 2.3 % (22 % of its
> answers were cut off here). The other student numbers change by at most 0.4 points. The statement below that students cannot
> combine skills holds for these three composition types only; see `v2_stage1_baselines.md`.

| Model | test_id (95 % CI) | Canonical | Mixed | test_ood (95 % CI) | Composition | Novel formula | Tokens (id) | Cut off (id / ood) % |
|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B base | 16.3 (14.1–18.5) | 21.0 | 10.2 | 0.8 (0.3–1.4) | 1.1 | 0.0 | 665 | 14.3 / 15.9 |
| Distillation (SFT v1) | 55.9 (52.7–58.9) | 60.4 | 50.0 | 1.7 (0.9–2.5) | 2.3 | 0.0 | 667 | 5.1 / 10.2 |
| GRPO only | 64.2 (60.9–67.0) | 69.5 | 57.2 | 2.3 (1.4–3.3) | 1.2 | 5.6 | 881 | 1.1 / 22.3 |
| **Distillation + GRPO** | **74.8 (72.1–77.4)** | **81.7** | **65.7** | **6.3 (4.8–7.9)** | 2.1 | **18.8** | 706 | 0.5 / 6.0 |
| Qwen3-4B base (target) | 45.0 (41.9–48.0) | 48.8 | 40.0 | 7.2 (5.6–8.7) | 8.7 | 2.8 | 583 | 2.3 / 2.3 |
| Qwen3-8B-FP8 (teacher) | 42.7 (39.5–45.8) | 45.4 | 39.1 | 11.2 (9.4–13.2) | 14.4 | 1.6 | 606 | 0.6 / 6.5 |

Paired bootstrap on the same items (points, 95 % CI):

| Comparison | test_id | test_ood |
|---|---|---|
| Distillation − base | +39.6 (36.2 to 42.8) | +0.9 (−0.1 to 1.9) |
| GRPO only − base | +47.9 (44.5 to 51.0) | +1.5 (0.4 to 2.6) |
| GRPO only − distillation | **+8.3 (4.9 to 11.3)** | +0.6 (−0.6 to 1.8) |
| Both − distillation | +18.9 (15.7 to 21.8) | +4.6 (3.1 to 6.3) |
| Both − GRPO only | +10.6 (7.6 to 13.9) | +4.0 (2.4 to 5.7) |
| Both − 4B base | +29.8 (26.3 to 33.3) | −0.9 (−3.0 to 1.5) |
| Both − 8B teacher | +32.1 (28.6 to 35.9) | −4.9 (−7.3 to −2.3) |

## What it shows

1. **Distillation + GRPO is clearly the best student in distribution**: 74.8 %, about 30 points above the 4B target and
   the 8B teacher, and better than either method alone.
2. **GRPO alone beats distillation by 8 points.** Stage 4 called them equal on 200 items (+1.5, CI −5.5 to 8.5); the larger
   sample resolves the difference. This compares one run of each method at similar GPU time, not the methods in general.
3. **The students did not learn to combine skills.** On held-out composition problems all three stay at 1–2 %, while
   the untrained 4B and 8B models reach 8.7 and 14.4 %. Most of that lead is `banked_stall_speed` (4B 19.6 %, 8B 41.2 %,
   best student 4.8 %).
4. The `test_ood` gain of the best student is one template, `euler_buckling_tube` (18.8 %, more than any other model).
   The 200-item estimates (8.0 % overall, 26 % on that template) were a little high.
5. The 4B target is 45.0 %, not 39.0 %: the first 200 items are harder for it than the other 800.

## Repeatability

Greedy runs are not identical between runs: with many requests in one batch, vLLM rounds differently, and one changed
token changes the rest of the answer. On the 200 items measured twice, only 0–28 % of the answers have the same text,
and 5.5–12 % of the `test_id` grades flip in one direction or the other. The largest net change was 4 points (71.0 to
75.0 % for distillation + GRPO). Over 1,000 items this effect is smaller than the sampling error in the table.

## By template

Accuracy in %, 39 to 41 items per template on `test_id` and 250 on `test_ood`.

| Template | 1.7B base | Distillation | GRPO only | Both | 4B | 8B |
|---|---|---|---|---|---|---|
| bolt_shear_stress | 24.4 | 73.2 | 87.8 | 92.7 | 80.5 | 78.0 |
| breguet_jet_range | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.5 |
| breguet_prop_range | 0.0 | 7.5 | 0.0 | 12.5 | 0.0 | 0.0 |
| cantilever_tip_deflection | 27.5 | 25.0 | 67.5 | 70.0 | 42.5 | 50.0 |
| drag_level_flight | 0.0 | 15.0 | 32.5 | 70.0 | 27.5 | 15.0 |
| dynamic_pressure | 57.5 | 77.5 | 97.5 | 77.5 | 77.5 | 72.5 |
| glide_range | 40.0 | 97.5 | 97.5 | 95.0 | 97.5 | 62.5 |
| isa_density | 0.0 | 38.5 | 17.9 | 74.4 | 15.4 | 20.5 |
| isa_pressure | 0.0 | 42.5 | 20.0 | 62.5 | 2.5 | 12.5 |
| jet_endurance | 0.0 | 2.5 | 0.0 | 12.5 | 5.0 | 0.0 |
| level_turn_radius | 57.5 | 97.5 | 97.5 | 100.0 | 62.5 | 82.5 |
| level_turn_rate | 15.0 | 100.0 | 90.0 | 97.5 | 45.0 | 65.0 |
| lift_coefficient_cruise | 0.0 | 7.5 | 42.5 | 62.5 | 2.5 | 2.5 |
| mach_to_tas | 17.5 | 97.5 | 92.5 | 97.5 | 82.5 | 50.0 |
| max_lift_to_drag | 0.0 | 50.0 | 65.0 | 100.0 | 20.0 | 12.5 |
| propellant_for_delta_v | 10.0 | 97.5 | 87.5 | 92.5 | 95.0 | 97.5 |
| rate_of_climb | 0.0 | 77.5 | 67.5 | 92.5 | 12.5 | 70.0 |
| reynolds_number | 2.5 | 7.5 | 37.5 | 80.0 | 7.5 | 2.5 |
| rocket_delta_v | 47.5 | 80.0 | 82.5 | 80.0 | 90.0 | 62.5 |
| rod_elongation | 7.5 | 60.0 | 75.0 | 70.0 | 67.5 | 40.0 |
| simply_supported_bending_stress | 20.0 | 62.5 | 85.0 | 62.5 | 60.0 | 62.5 |
| speed_of_sound | 20.0 | 97.5 | 95.0 | 100.0 | 90.0 | 62.5 |
| stall_speed | 0.0 | 25.0 | 85.0 | 90.0 | 22.5 | 10.0 |
| thermal_stress | 15.0 | 60.0 | 85.0 | 85.0 | 42.5 | 42.5 |
| thin_wall_hoop_stress | 45.0 | 97.5 | 95.0 | 92.5 | 75.0 | 90.0 |
| *ood:* banked_stall_speed | 3.2 | 4.8 | 2.0 | 3.2 | 19.6 | 41.2 |
| *ood:* breguet_mach_range | 0.0 | 0.0 | 0.8 | 0.0 | 0.8 | 0.0 |
| *ood:* fuselage_hoop_stress | 0.0 | 2.0 | 0.8 | 3.2 | 5.6 | 2.0 |
| *ood:* euler_buckling_tube | 0.0 | 0.0 | 5.6 | 18.8 | 2.8 | 1.6 |
