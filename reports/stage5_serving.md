# Stage 5: quantisation and serving

21-22 December 2026. Final model `checkpoints/grpo-v1` (distillation + GRPO) in four formats, vLLM 0.35 on the RTX 5080.
Accuracy: 1,000 items per split, greedy, prompts `p2`. Difference to bf16: paired bootstrap, points, 95 % CI.

| Format | Weights on GPU | test_id | vs bf16 | test_ood | vs bf16 | tok/s, 1 request | tok/s, 64 requests |
|---|---|---|---|---|---|---|---|
| **bf16** | 3.22 GiB | **74.8** | | **6.3** | | 204 | 5,415 |
| FP8 | 1.90 GiB | 72.0 | −2.8 (−4.9 to −0.5) | 5.3 | −1.0 (−2.8 to 0.7) | 287 | 6,436 |
| GPTQ 4-bit | 1.27 GiB | 69.9 | −4.9 (−7.2 to −2.6) | 4.3 | −2.0 (−3.8 to −0.3) | 367 | 6,066 |
| AWQ 4-bit | 1.27 GiB | 50.4 | −24.4 (−27.5 to −21.3) | 1.1 | −5.2 (−6.9 to −3.6) | 369 | 5,922 |

Speed is measured on `val`: 25 questions one at a time, and 500 questions with 64 in flight (one run each).
An answer takes 3.4 s in bf16, 2.4 s in FP8 and about 2.0 s in 4-bit.

* **The plan's target, 4-bit within 2 points of bf16, is not met.** GPTQ loses 4.9 points; FP8 also loses 2.8.
* **bf16 stays the default** (`scripts/serve.sh`): it fits easily and is the most accurate. FP8 is the choice when
  latency matters, GPTQ when memory does.
* **Do not use the AWQ checkpoint.** See the next section.

## Why AWQ is so much worse

Further 4-bit variants, greedy on the 500 `val` questions (bf16: 74.6 %, FP8: 71.2 %):

| 4-bit method | Format | Calibration examples | val |
|---|---|---|---|
| Plain rounding | asymmetric | none | 41.8 |
| AWQ | asymmetric | 128 | 48.2 |
| AWQ without duo scaling | asymmetric | 64 | 54.2 |
| GPTQ | asymmetric | 256 | 69.4 |
| GPTQ | symmetric | 256 | 70.2 |

* The number format is not the cause: GPTQ in the same asymmetric format is as good as in the symmetric one.
* This model is very sensitive to 4-bit rounding: without any correction it loses 33 points. A calculation is a long
  chain in which one wrong digit spoils the answer.
* AWQ rescales weights before rounding and recovers a part of the loss (6 to 12 points here). GPTQ corrects the
  rounding error itself and recovers most of it. AWQ was tried with fewer examples, because more did not fit in memory,
  and only in the llm-compressor implementation, so this is a result for this set-up and not for AWQ in general.

## Serving and the MCP tools

`bash scripts/serve.sh` starts vLLM with the bf16 model. `certiflight.mcp_server` offers two tools over stdio:

* `solve(problem)`: 8 samples at temperature 0.7, majority answer (within 1 %, any compatible unit), votes, one solution.
* `check(problem, answer)`: compares an answer with that majority; "inconclusive" if at most half of the samples agree.

Both were called through an MCP client with the real model; an answer took 4 to 9 s. The server also starts from Windows
through `wsl.exe`. Neither tool has a reference, so each result carries a note on what the agreement means.

## What agreement is worth

(Version 1. For the version 2 model see `v2_stage6_release.md`.)

Majority of 8 samples with the served model. Right answers out of all questions with that many votes:

| Votes for the majority answer | val (500) | test_id (1,000) | test_ood (first 400) |
|---|---|---|---|
| 8 of 8 | 311 / 344 (90 %) | 606 / 690 (**88 %**) | 0 / 23 (**0 %**) |
| 7 | 40 / 51 (78 %) | 78 / 103 (76 %) | 1 / 38 (3 %) |
| 5-6 | 20 / 42 (48 %) | 63 / 95 (66 %) | 3 / 87 (3 %) |
| 0-4 | 11 / 63 (17 %) | 18 / 112 (16 %) | 18 / 252 (7 %) |
| All (majority vote) | 76.4 % | 76.5 % | 5.5 % |
| Average single sample | 73.3 % | 73.0 % | 4.9 % |

* **On trained problem types agreement is a useful signal; on other types it is worthless.** All 23 unanimous answers on
  held-out questions are wrong. The tool cannot know which case it is in, so the note states both numbers.
* Unanimous wrong answers read, one per held-out template: the model runs the nearest trained procedure and drops what is
  new. It leaves out the airspeed in the Breguet range, the outside pressure in the fuselage stress and the load factor
  in the banked stall.
* On trained types, unanimous errors concentrate in a few templates: `breguet_jet_range` 0 of 6 right, `jet_endurance`
  2 of 9, `isa_pressure` 15 of 27, `isa_density` 21 of 32.
* Training made the model surer of itself. On the first 200 `test_id` items the distilled model was unanimous on 62 and
  right on all 62; after GRPO it was unanimous on 136 and right on 119.
* Voting adds about 3 points over a single sample and costs 8 times the tokens.
