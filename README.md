# Certiflight

**Teaching small open language models to do aerospace engineering calculations that pass an independent check.**

The name is *certify* + *flight*. In aviation nothing flies until it is certified. Here no answer
counts until an independent verifier has checked its value and its unit, and that check is also the
training signal.

The pipeline:

1. **Generate** parameterised engineering problems (atmosphere, aerodynamics, flight performance,
   structures, propulsion), single and combined, with mixed SI/imperial units and an exact reference answer.
2. **Verify** a model's answer automatically: parse the value and unit, convert, compare with a tolerance.
3. **Post-train** a small open model (Qwen3-1.7B) with distillation (SFT) and then GRPO, using the verifier as the reward
   (reinforcement learning with verifiable rewards, RLVR).
4. **Evaluate** on problem types and combinations the model never trained on and on real exam questions, **quantise**, **serve**,
   and **release** with a model card that states the known limits.

**Download:** version 2 [model](https://huggingface.co/Apheironn/Certiflight-1.7B-code) and
[combined problems](https://huggingface.co/datasets/Apheironn/certiflight-composed) · version 1
[model](https://huggingface.co/Apheironn/Certiflight-1.7B) and [data set](https://huggingface.co/datasets/Apheironn/certiflight-v0)

## Result

A 1.7B model trained on one 16 GB GPU solves 98.1 % of new problems of the trained types, and 67 to 85 % of problems that combine the
trained formulas in ways it has never seen, about three times as many as the untrained 8B model. On **real exam questions it did not improve**: it is worse there
than version 1. Part of its skill is **tied to the way the training questions are asked**: the same calculations reworded give 76 %, asked in reverse 62 %.

| 1,000 generated problems per row | Qwen3-1.7B, untrained | Version 1 (text) | **Version 2 (code)** | Qwen3-8B, untrained (code) |
|---|---|---|---|---|
| 25 trained types, new numbers | 16.3 % | 74.4 % | **98.1 %** | 54.1 % |
| 7 pairs of formulas, never trained | 0.9 % | 34.3 % | **67.2 %** | 24.8 % |
| Chains of 3 or 4 formulas, never trained | 0.3 % | 23.8 % | **84.6 %** | 25.8 % |
| 4 held-out problem types | 0.7 % | 6.4 % | **34.3 %** | 20.0 % |

| 133 real exam questions (GATE), mean of 8 answers | Accuracy |
|---|---|
| Qwen3-1.7B, untrained | 20.5 % |
| Version 1 | 21.8 % |
| **Version 2** | **15.0 %** |
| Qwen3-4B / 8B, untrained | 38.8 / 48.1 % |

| The 25 trained types, asked in other forms (500 problems) | Version 1 | **Version 2** | Qwen3-8B, untrained (code) |
|---|---|---|---|
| Phrased as in training | 73.4 % | **98.4 %** | 53.4 % |
| With irrelevant values added | 67.2 % | **91.8 %** | 50.4 % |
| Reworded | 64.8 % | **76.4 %** | 50.4 % |
| Reversed: result given, an input asked | 56.4 % | **62.4 %** | 48.2 % |

Training had three wordings per type. Details: [reports/v2_stage7_question_forms.md](reports/v2_stage7_question_forms.md).

* **Version 1** (text): distillation from Qwen3-8B, then GRPO. The model does the arithmetic itself.
* **Version 2** (code): GRPO also on combined problems, and the model writes a short Python program that computes the answer.
* A further model was taught 128 new problem types from the exam syllabus. It learned those and nothing else (18.2 % on the exam), and is not released:
  [reports/v2_stage5_syllabus.md](reports/v2_stage5_syllabus.md).
* Another one practised 680 other wordings and reversed questions. Reversed questions improved on the types it practised (60 to 87 %), other wordings only from 76 to 80 %. That missed the goal
  fixed before the training, so it is not released either: [reports/v2_stage8_varied_practice.md](reports/v2_stage8_varied_practice.md).
* Another one practised reading formula handbook pages placed in the prompt. On 40 problem types it never practised it rose from 35 to 53 % with the right pages. Without pages it lost 10 points on the 4 held-out
  problem types of the first table, and 5 was the limit fixed before. So it is not released and was not tried on the exam: [reports/v2_stage10_reading_practice.md](reports/v2_stage10_reading_practice.md).
* Last, the untrained 1.7B was trained twice with its thinking mode on, on broad real questions. The first run failed. The second, which got through 408 questions in 8 hours, gave no gain on 1,155 aerospace, mechanics and thermal engineering questions of
  [SuperGPQA](https://huggingface.co/datasets/m-a-p/SuperGPQA): 28.3 % against 28.7 % untrained. Switching the thinking mode on, which is the work of Qwen, brings 10 points (18.4 to 28.7 %). Version 2 has 3.6 % there: it mostly
  writes a number where a letter is asked, and about 8 to 9 % if the nearest option is counted. It is a specialist for its own kinds of problems: [reports/v3_stage2_exam.md](reports/v3_stage2_exam.md).

Greedy, at most 4,096 tokens; 8B on the combined problems: first 500. The project in a few pages, with what worked and what did not:
[docs/WRITEUP.md](docs/WRITEUP.md).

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

**Combined problems** (`python -m certiflight.compose --out data/v1`): 10,000 training problems from 14 pairs of formulas, 1,000 test problems
from 7 other pairs, and 1,000 from chains of three or four. `python -m certiflight.dataset_v2` writes the 128 types and 26 chains of the syllabus experiment.
The exam questions are not included, because the papers are not ours to redistribute; `certiflight.realset` documents the format and the grading.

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
  (with `pint`), which runs in a restricted subprocess, and its printed `ANSWER:` line is graded. `--mode code_si`: the same
  with a plan first and plain numbers in SI units; version 2 uses this one. Give text runs `--max-tokens 4096`.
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

Version 2, after `certiflight.translate` has turned verified text solutions into programs
([reports/v2_stage4_code.md](reports/v2_stage4_code.md)):

```bash
python -m certiflight.distill build runs/code-translated-v1 --mode code_si --out data/distill/code-v1
python -m certiflight.train_sft --data data/distill/code-v1 --out checkpoints/sft-code-v1
MAX_LEN=2048 bash scripts/grpo.sh checkpoints/sft-code-v1/merged checkpoints/grpo-code-comp-v1 --mode code_si --composed data/v1 \
  --max-tokens 1024 --max-steps 450
```

SFT is LoRA with the loss on the solution tokens only. GRPO uses the verifier as reward and samples from a separate
vLLM server, which `scripts/grpo.sh` starts and stops. Training needs `pip install -e '.[train]'` in one virtual
environment (`.venv`) and vLLM in another (`.venv-vllm`). On an RTX 5080, SFT took 36 minutes and GRPO 5 to 6 hours.

## Serve, and use from an MCP client

```bash
bash scripts/serve.sh Apheironn/Certiflight-1.7B-code    # vLLM with the final model on 127.0.0.1:8000
python -m certiflight.mcp_server                    # normally started by the MCP client; pip install -e '.[mcp]'
```

Entry for an MCP client on the same machine (on Windows with WSL2, use `wsl.exe` as the command and
`-d <distribution> -e <path>/python -m certiflight.mcp_server` as arguments):

```json
{"mcpServers": {"certiflight": {"command": "/path/to/python", "args": ["-m", "certiflight.mcp_server"]}}}
```

* `solve(problem)` samples 8 solutions and returns the majority answer, how many samples agree, and one worked solution.
* `check(problem, answer)` compares an answer with the model's own majority answer.

The server runs the programs the model writes, on Linux only and without network or access to your files (user namespaces and Landlock); without this
protection it refuses to start. For the version 1 model use `--mode cot`. Neither tool has a reference answer, so neither verifies anything: what agreement is worth is in
[reports/v2_stage6_release.md](reports/v2_stage6_release.md). Quantised variants were measured for version 1 only: [reports/stage5_serving.md](reports/stage5_serving.md).

## Reports

Each stage has a report written when it finished. Version 1:

1. [Baselines](reports/stage1_baseline.md) and [environment](reports/stage1_environment.md)
2. [Verifier-filtered distillation](reports/stage2_distillation.md)
3. [GRPO](reports/stage3_grpo.md)
4. [Four-way comparison](reports/stage4_rl.md) on 200 problems, replaced by the [final table](reports/final_table.md) on 1,000
5. [Quantisation and serving](reports/stage5_serving.md)

Version 2 (the model called V3b in these reports is the released one):

1. [Real exam questions, combined problems, code: the starting point](reports/v2_stage1_baselines.md)
2. [Training on combined problems](reports/v2_stage2_composed.md) (V3a)
3. [Trial](reports/v2_stage3_code_trial.md) and [full run](reports/v2_stage4_code.md) with code answers (V3b)
4. [Teaching the exam syllabus](reports/v2_stage5_syllabus.md) (V5), which failed
5. [The released model](reports/v2_stage6_release.md): exam result and what agreement is worth
6. [The same calculations in other forms](reports/v2_stage7_question_forms.md): how far the model depends on the wording
7. [Practice with other wordings and reversed questions](reports/v2_stage8_varied_practice.md) (V6), which missed its goal
8. A formula handbook in the prompt (H1): [without training](reports/v2_stage9_handbook.md) and [with practice in reading it](reports/v2_stage10_reading_practice.md), both of which missed their goal

Afterwards, thinking mode and broad real questions, not released:

1. [First training](reports/v3_stage1_thinking.md), which failed
2. [Second training and the exam](reports/v3_stage2_exam.md): no gain over the untrained model

## How it was made

Everything ran on one PC with an RTX 5080 (16 GB): about 13 GPU hours for version 1, teacher included, and about 14 for version 2 with its
intermediate text model, plus comparisons and evaluations. The code, the experiment runs and the reports were made with the help
of [Claude Code](https://claude.com/claude-code). This repository starts from the finished version; the
development history is not included.

## License

MIT
