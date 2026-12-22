# Stage 1: baseline evaluation

Hardware: RTX 5080 (16 GB), WSL2, vLLM 0.35.0. Greedy decoding (temperature 0), non-thinking mode,
`max_tokens` 1536, first 200 items of `test_id` (8 per template, balanced). Data `v0`, seed 0.

## Results so far (prompt version `p2`)

Greedy unless noted. `pass@k` from 8 samples at temperature 0.7, top_p 0.8, top_k 20.

| Model | Mode | Split | Accuracy % (95 % CI) | Canonical | Mixed | Wrong value | Unit/format | Truncated | Tokens/sample | pass@1 / @4 / @8 |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B | CoT | test_id | **18.5** (13.5–24.0) | 25.0 | 9.5 | 68.5 | 13.0 | 12.5 | 658 | 16.6 / 29.8 / 37.0 |
| Qwen3-1.7B | PoT | test_id | **24.0** (18.5–30.0) | 31.9 | 13.1 | 64.5 | 11.5 | 1.5 | 429 | 24.2 / 38.6 / 44.5 |
| Qwen3-4B | CoT | test_id | **39.0** (32.5–46.0) | 42.2 | 34.5 | 59.5 | 1.5 | 1.5 | 570 | |
| Qwen3-4B | PoT | test_id | **26.0** (20.0–32.0) | 34.5 | 14.3 | 19.5 | 54.5 | 4.5 | 330 | |
| Qwen3-1.7B | CoT | test_ood | **0.5** (0.0–1.5) | 1.0 | 0.0 | 87.5 | 12.0 | 11.5 | 828 | |
| Qwen3-1.7B | PoT | test_ood | **0.5** (0.0–1.5) | 1.0 | 0.0 | 75.5 | 24.0 | 5.0 | 702 | |
| Qwen3-4B | CoT | test_ood | **8.5** (4.5–12.5) | 7.6 | 9.5 | 91.5 | 0.0 | 0.0 | 894 | |
| Qwen3-4B | PoT | test_ood | **12.5** (8.0–17.0) | 19.0 | 5.3 | 7.0 | 80.5 | 6.0 | 556 | |

Qwen3-4B CoT on `test_ood` by template: banked stall speed 20 %, Breguet at Mach 4 %, Euler buckling 4 %,
fuselage hoop stress 6 %.

Throughput on the 5080 (32 concurrent requests): about 3,100 tok/s for 1.7B, 1,700 tok/s for 4B, and
7,000–7,700 tok/s when sampling 8 completions per prompt.

## Observations

1. **The task has a lot of headroom.** Best in-distribution score is 39 % (4B, CoT); held-out templates are
   at 0.5–12.5 %. Far from the "too easy" threshold (85 %) set in the plan.
2. **Unit conversion is the main weakness of the small model.** For 1.7B, mixed units more than halve accuracy
   in both modes. 4B is much more robust (34.5 % vs 42.2 % with CoT).
3. **There is signal for RL.** For 1.7B, pass@8 is about twice pass@1 (CoT 16.6 → 37.0, PoT 24.2 → 44.5):
   the model often finds a correct solution, just not reliably. That gap is what GRPO trains on.
4. **Most CoT failures are real reasoning errors** (wrong formula, missed conversion, invented assumptions such
   as CL = 1). 1.7B CoT also loops under greedy decoding (12.5 % truncated).
5. **4B PoT failures are mostly crashing programs** (60.5 % runtime errors on `test_ood`). Two causes:
   * `ureg.in`: questions show inches as "in", the model writes `ureg.in`, which is a Python keyword. In one
     sample the formula and arithmetic were right and only this failed. This measures pint trivia, not
     engineering, so the PoT prompt now documents pint unit names (prompt version `p3`).
   * pint `DimensionalityError`: the formula was dimensionally wrong (e.g. CLmax in the numerator of the stall
     speed). This is a fair failure, and a useful one: in PoT mode pint acts as an automatic unit checker.

## Harness bugs found by reading samples (all fixed, with regression tests)

The first run reported 2.5 % (CoT) and the second 4.0 % (PoT). Reading the raw outputs showed three problems
in the evaluation, not in the model:

| Symptom | Cause | Fix |
|---|---|---|
| CoT `bad_unit` 59.5 % | The prompt showed the format as `ANSWER: <number> <unit>`; the model copied `<unit>` literally | Concrete examples in the prompt; copied templates are counted as their own failure (`placeholder`) |
| CoT `bad_number` 15 % | `### Final Answer:` matched the answer regex and swallowed the real `ANSWER:` line below it | Answer line must start the line and hold the value on the same line |
| PoT runtime errors 58.5 % | The model appends an untagged "Output:" block with the output it *expects*; the harness ran that block as code | Run the last `python`-tagged block; untagged blocks only if they compile |

Lesson: aggregate numbers were misleading until individual samples were read. `certiflight.inspect_run`
and `certiflight.regrade` now make that a routine step.

## Prompt experiment p3 (reverted)

`p3` added short pint usage notes to the PoT prompt (`ureg.inch`, unit names, "math needs plain numbers").
It made PoT much worse, so it was reverted:

| Model | PoT p2 | PoT p3 |
|---|---|---|
| Qwen3-1.7B, test_id | 24.0 % | 13.5 % |
| Qwen3-1.7B, pass@8 | 44.5 % | 23.0 % |
| Qwen3-4B, test_id | 26.0 % | 11.0 % |
| Qwen3-4B, test_ood | 12.5 % | 1.0 % |

With the notes, models used pint for everything and the programs crashed: 125 of 200 Qwen3-4B `test_ood`
programs failed, almost all with `DimensionalityError` (a constant without units, a quantity passed to a
`math` function). **PoT is very sensitive to the prompt;** one well-meant paragraph halved accuracy.

## Teacher candidate: Qwen3-8B-FP8 (prompt p2/p3 identical for CoT)

| Mode | test_id | Canonical | Mixed | test_ood |
|---|---|---|---|---|
| CoT | **41.0** (34.0–47.5) | 46.6 | 33.3 | **13.5** (9.0–18.0) |
| PoT (p3) | 37.0 (30.0–43.5) | 43.1 | 28.6 | 19.0 (13.5–24.5) |

### Thinking mode (Qwen3-8B-FP8, CoT, test_id, temperature 0.6, top_p 0.95, max_tokens 7000)

| | Accuracy | Wrong value | Truncated | Tokens/sample | Throughput |
|---|---|---|---|---|---|
| Non-thinking | 41.0 % | 58.0 % | 1.0 % | 618 | 1,755 tok/s |
| Thinking | 26.0 % | **0.0 %** | **74.0 %** | 6,473 | 364 tok/s |

Every failure in thinking mode is a truncation: **all 52 answers that finished within 7,000 tokens were correct.**
These were probably the easier items, so this is not an accuracy estimate, but thinking mode is clearly much
stronger, at roughly 10× the tokens. Long sequences also fill the 16 GB KV cache, so throughput drops 5×.

This frames the project: **distil thinking-quality answers into a small model that answers without thinking,
at a tenth of the cost.**

## Decisions

1. **Main mode: CoT.** The rule fixed before the p3 runs (higher Qwen3-1.7B pass@8 on `test_id`) selects CoT
   (37.0 % vs 23.0 % for PoT p3). For transparency: applied to PoT p2 (44.5 %) it would have selected PoT. The
   decision also rests on practical grounds: CoT scales with model size (18.5 → 39.0 → 41.0 % for 1.7B → 4B → 8B),
   the teacher is better in CoT, it is much less prompt-sensitive, and GRPO needs no code execution in the reward
   loop. PoT stays a secondary result and comes back with tool use in stage 5.
2. **Student: Qwen3-1.7B.** Target to beat after training: **Qwen3-4B base, 39.0 % CoT on `test_id`**.
3. **Teacher: Qwen3-8B-FP8, two stages.** Non-thinking is fast but only 41 %; thinking mode is far more
   accurate but costs about 10× the tokens (see below). Stage A: non-thinking, 4 samples per training question,
   keep verified solutions. Stage B: thinking mode with a larger budget, only for questions Stage A could not
   solve; keep the verified solution written after the thinking block.
4. **Prompts frozen at p2** (CoT unchanged since p2; PoT reverted to p2). A test pins their SHA-256.

## Open items

- [x] Qwen3-8B-FP8 thinking mode, CoT, `test_id` (teacher check)
- [ ] Error taxonomy on ~50 wrong answers (formula / unit conversion / arithmetic / assumption / format)
- [ ] Optional: a ~3B Mistral model if an Apache-2.0 one is available
