# Certiflight

**Teaching small open language models to do aerospace engineering calculations that pass an independent check.**

The name is *certify* + *flight*. In aviation nothing flies until it is certified. Here no answer
counts until an independent verifier has checked its value and its unit, and that check is also the
training signal.

The pipeline:

1. **Generate** parameterised engineering problems (atmosphere, aerodynamics, flight performance,
   structures, propulsion) with mixed SI/imperial units and an exact reference answer.
2. **Verify** a model's answer automatically: parse the value and unit, convert, compare with a tolerance.
3. **Post-train** a small open model (Qwen3-1.7B) with distillation (SFT) and then GRPO, using the verifier as the reward
   (reinforcement learning with verifiable rewards, RLVR).
4. **Evaluate** on held-out problem types the model never trained on, **quantise**, **serve**,
   and **release** with a model card that states the known limits.

**Download:** [model](https://huggingface.co/Apheironn/Certiflight-1.7B) · [data set](https://huggingface.co/datasets/Apheironn/certiflight-v0)

## Result

A 1.7B model trained on one 16 GB gaming GPU solves 74.8 % of new problems of the trained types, against 16.3 % before
training and 45.0 % for the untrained 4B model. It does **not** learn to combine skills: on held-out problem types it
stays at 6.3 %, below the untrained 8B model.

| Model | Trained problem types (`test_id`) | Held-out types (`test_ood`) |
|---|---|---|
| Qwen3-1.7B, untrained | 16.3 % | 0.8 % |
| + distillation | 55.9 % | 1.7 % |
| + GRPO, no distillation | 64.2 % | 2.3 % |
| **+ distillation, then GRPO** | **74.8 %** | **6.3 %** |
| Qwen3-4B, untrained | 45.0 % | 7.2 % |
| Qwen3-8B-FP8, untrained (the teacher) | 42.7 % | 11.2 % |

1,000 problems per column, greedy, the model does all arithmetic itself. Confidence intervals and results per problem
type: [reports/final_table.md](reports/final_table.md). The project in two pages: [docs/WRITEUP.md](docs/WRITEUP.md).

## Why

Engineering teams want small, self-hostable models they can trust. A model that cannot keep its units
straight is not useful for engineering work, however fluent it sounds. Calculations are a good test bed:
every answer can be checked exactly, so improvements are measured instead of assumed.

## Dataset (v0)

| Split | Size | Content |
|---|---|---|
| `train` | 20,000 | 25 training templates |
| `val` | 500 | same templates, fresh samples |
| `test_id` | 1,000 | same templates, fresh samples (in-distribution) |
| `test_ood` | 1,000 | 4 **held-out** templates: 3 compose trained skills, 1 needs an unseen formula |

* About half the items mix units (ft, kt, lb, lbf, psi, ksi, slug/ft³, lb/(lbf·h), ...) and ask for the
  answer in a different unit than the inputs.
* Answers are computed from the numbers **as displayed** (after rounding), so they are exactly reachable.
* Splits are deduplicated across each other. Test sets do not change when the train size changes.
* `manifest.json` records the seed, generator version, per-template counts and a SHA-256 for each file.

Example (`breguet_mach_range`, held out):

```
Q: Estimate the Breguet cruise range of an airliner flying Mach 0.77 at 29600 ft (ISA).
   L/D: 17.8. TSFC: 19 mg/(N·s). Initial cruise mass: 109000 kg. Cruise fuel: 24500 lb.
   Give the cruise range in km.
A: 2402 km
```

| Family | Training templates | Held-out templates |
|---|---|---|
| Atmosphere (ISA) | density, pressure, speed of sound, Mach→TAS | |
| Aerodynamics | dynamic pressure, cruise CL, stall speed, drag polar, (L/D)max, Reynolds number | banked stall speed |
| Performance | Breguet jet & prop range, jet endurance, turn radius & rate, rate of climb, glide range | Breguet range at given Mach + altitude |
| Structures | rod elongation, cantilever deflection, beam bending stress, thermal stress, bolt shear, hoop stress | fuselage hoop stress from cabin/cruise altitude; Euler buckling of a tube |
| Propulsion | rocket Δv, propellant for Δv | |

## Answer format and verifier

The model ends its response with one line:

```
ANSWER: <number> <unit>
```

`certiflight.verify.check(response, item)` returns a `VerifyResult` with `correct`, a failure `reason`
(`no_answer`, `bad_number`, `bad_unit`, `dim_mismatch`, `wrong_value`), the relative error, and whether
the unit matched the request. It handles scientific notation, `× 10³`, thousands separators, LaTeX,
superscripts, and common aviation unit spellings (`kts`, `NM`, `fpm`, ...).

## Quickstart

```bash
pip install -e ".[dev]"
make test                    # under a minute
make preview                 # 2 sample questions per template
make data                    # writes data/v0/{train,val,test_id,test_ood}.jsonl + manifest.json
```

## Evaluate a model

Any OpenAI-compatible server works: vLLM on Linux/WSL2, llama.cpp or LM Studio on Windows, or a cloud API.

```bash
vllm serve Qwen/Qwen3-1.7B --max-model-len 4096 --generation-config vllm       # terminal 1
python -m certiflight.eval --model Qwen/Qwen3-1.7B --mode cot --split test_id --limit 200 --no-think   # terminal 2
python -m certiflight.report runs/*                                              # compare runs
```

* `--mode cot`: the model does the arithmetic itself. `--mode pot`: the model writes a Python program
  (with `pint`), which runs in a restricted subprocess, and its printed `ANSWER:` line is graded.
* Each run writes `runs/<time>_<model>_<mode>_<split>/` with `config.json` (arguments, git commit,
  data hash), `results.jsonl` (every sample, graded), `summary.json` and `summary.md`
  (accuracy with 95 % bootstrap CIs by family, difficulty, unit mode, OOD kind and template;
  failure reasons; tokens per sample and throughput).
* `--n 8 --temperature 0.7` adds pass@k, which estimates how much headroom RL has.
* Long runs save every finished item as they go (`results.partial.jsonl`). A run that was stopped, or
  whose requests failed (counted as `request_error`), continues with `--resume runs/<run folder>`.
  For long thinking-mode runs, set `--concurrency` to about twice the "Maximum concurrency" vLLM
  prints at startup, so requests do not wait for KV-cache space.

## Train

```bash
python -m certiflight.distill build runs/*teacherA runs/*teacherB --out data/distill/v1   # verified teacher solutions
python -m certiflight.train_sft --model Qwen/Qwen3-1.7B --data data/distill/v1 --out checkpoints/sft-v1
bash scripts/grpo.sh checkpoints/sft-v1/merged checkpoints/grpo-v1 --max-steps 450 --eval-every 25
```

SFT is LoRA with the loss on the solution tokens only. GRPO uses the verifier as reward and samples from a separate
vLLM server, which `scripts/grpo.sh` starts and stops. Training needs `pip install -e '.[train]'` in one virtual
environment (`.venv`) and vLLM in another (`.venv-vllm`). On an RTX 5080, SFT took 36 minutes and GRPO about 6 hours.

## Serve, and use from an MCP client

```bash
bash scripts/serve.sh Apheironn/Certiflight-1.7B    # vLLM with the final model on 127.0.0.1:8000
python -m certiflight.mcp_server                    # normally started by the MCP client; pip install -e '.[mcp]'
```

Entry for an MCP client on the same machine (on Windows with WSL2, use `wsl.exe` as the command and
`-d <distribution> -e <path>/python -m certiflight.mcp_server` as arguments):

```json
{"mcpServers": {"certiflight": {"command": "/path/to/python", "args": ["-m", "certiflight.mcp_server"]}}}
```

* `solve(problem)` samples 8 solutions and returns the majority answer, how many samples agree, and one worked solution.
* `check(problem, answer)` compares an answer with the model's own majority answer.

Neither tool has a reference answer, so neither verifies anything. What agreement is worth, and the accuracy and speed
of the quantised variants, is in [reports/stage5_serving.md](reports/stage5_serving.md).

## Reports

The project went through five stages, each with a report written when it finished:

1. [Baselines](reports/stage1_baseline.md) and [environment](reports/stage1_environment.md)
2. [Verifier-filtered distillation](reports/stage2_distillation.md)
3. [GRPO](reports/stage3_grpo.md)
4. [Four-way comparison](reports/stage4_rl.md) on 200 problems, replaced by the [final table](reports/final_table.md) on 1,000
5. [Quantisation and serving](reports/stage5_serving.md)

## How it was made

Everything ran on one PC with an RTX 5080 (16 GB): about 13 GPU hours for the final model, teacher included, and 7 more
for the GRPO-only comparison, plus the evaluations. The code, the experiment runs and the reports were made with the help
of [Claude Code](https://claude.com/claude-code). This repository starts from the finished version; the
development history is not included.

## License

MIT
