---
license: apache-2.0
base_model: Qwen/Qwen3-1.7B
datasets:
- Apheironn/certiflight-v0
language:
- en
pipeline_tag: text-generation
library_name: transformers
tags:
- engineering
- aerospace
- grpo
- distillation
- reasoning
---

# Certiflight-1.7B

Qwen3-1.7B, post-trained to solve short aerospace engineering calculations: ISA atmosphere, aerodynamics, aircraft
performance, structures and rocket propulsion, with SI and imperial units. The model works step by step, does the
arithmetic itself, and ends with one line such as `ANSWER: 12.4 kN`.

This is version 1. [Certiflight-1.7B-code](https://huggingface.co/Apheironn/Certiflight-1.7B-code) (version 2) writes the calculation as a program and is far
better on the generated problems, but worse on real exam questions.

**Its answers are not verified and must not be used for design, certification, flight planning or operation.** It is a
research model. On the problem types it was trained on, about one answer in four is wrong; on other types, nearly all are.

Code, data generator, verifier and full reports: [github.com/Apheironn/certiflight](https://github.com/Apheironn/certiflight).
Problems: [Apheironn/certiflight-v0](https://huggingface.co/datasets/Apheironn/certiflight-v0).

## Results

Accuracy in %, 1,000 problems per column, greedy, non-thinking mode. An answer is right if value and unit are within
1 % of the reference (2 % for some atmosphere problems). Brackets: 95 % confidence interval.

| Model | Trained types, new numbers | Held-out types |
|---|---|---|
| Qwen3-1.7B (start) | 16.3 (14.1–18.5) | 0.8 (0.3–1.4) |
| **Certiflight-1.7B** | **74.8 (72.1–77.4)** | **6.3 (4.8–7.9)** |
| Qwen3-4B | 45.0 (41.9–48.0) | 7.2 (5.6–8.7) |
| Qwen3-8B-FP8 | 42.7 (39.5–45.8) | 11.2 (9.4–13.2) |

With canonical units the model reaches 81.7 %, with mixed units 65.7 %.

Measured later, with version 2: on 133 real exam questions (GATE) this model reaches 21.8 %, the untrained start model 20.5 % and Qwen3-8B 48.1 %. The
training gave no measurable gain on real questions.

## Use

Use the exact system prompt the model was trained with, and switch thinking mode off. With vLLM:

```bash
vllm serve Apheironn/Certiflight-1.7B --served-model-name certiflight --max-model-len 4096 --generation-config vllm
```

```python
from openai import OpenAI
from certiflight.prompts import SYSTEM_COT   # github.com/Apheironn/certiflight

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
reply = client.chat.completions.create(
    model="certiflight", temperature=0, max_tokens=1536,
    messages=[{"role": "system", "content": SYSTEM_COT},
              {"role": "user", "content": "What is the stall speed in level flight of a 21600 kg aircraft "
               "(wing area 143 m², CLmax 1.3) at an ISA altitude of 440 m? Give the stall speed in m/s."}],
    extra_body={"chat_template_kwargs": {"enable_thinking": False}})
```

State all values with units and name the unit you want. The repository also has an MCP server that samples 8 solutions
and reports how many agree.

## Known limits

* **New combinations of known steps often fail**: 34.3 % right on seven new pairs of formulas, 2 % on the three combinations among the held-out types. The model tends to apply the nearest procedure it was trained on and to
  drop what is new. In the answers read, it left out the load factor in a banked stall, the outside pressure in a cabin
  pressure problem, and the airspeed in a range problem.
* **It can be unanimous and wrong.** When 8 of 8 samples agree, the answer is right in 88 % of cases on trained types
  (606 of 690), but in 0 of 23 on held-out types. Agreement does not detect a problem outside its range.
* **Weak even on trained types:** Breguet range (jet 0 %, propeller 12.5 %) and jet endurance (12.5 %).
* Many remaining errors are arithmetic slips and early rounding, with a correct method above them.
* Tested only on synthetic English problems with all values given. Other languages, figures, missing data and
  conversation were not tested, and other abilities of the base model may have got worse.
* Quantisation costs accuracy: 72.0 % with FP8 and 69.9 % with 4-bit GPTQ.

## Training

1. **Distillation.** Qwen3-8B-FP8 solved 6,000 training problems; only solutions the verifier accepted were kept (6,680
   for training). LoRA (r 32), 2 epochs. 16.3 → 55.9 %.
2. **GRPO** on 7,200 other training problems, 8 samples each, 450 steps, LoRA (r 32). The reward is 1 if the verifier
   accepts the final answer, with small penalties for an unreadable answer or a missing unit. 55.9 → 74.8 %.

Everything ran on one RTX 5080 (16 GB) in about 13 GPU hours, teacher included. The weights here are the merged model in
bf16. No test problem was used in training. The reward looks only at the final answer, not at the method.

## Licence

Apache 2.0, as for the base model. Changes to the original: the weights were fine-tuned as described above.
