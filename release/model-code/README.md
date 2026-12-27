---
license: apache-2.0
base_model: Qwen/Qwen3-1.7B
datasets:
- Apheironn/certiflight-v0
- Apheironn/certiflight-composed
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
- code
---

# Certiflight-1.7B-code

Qwen3-1.7B, post-trained to solve short aerospace engineering calculations by writing them as a program: ISA atmosphere, aerodynamics,
aircraft performance, structures and rocket propulsion, with SI and imperial units. The model gives a short plan and one Python program. Running
the program prints the answer, for example `ANSWER: 12.4 kN`. This is version 2; version 1 is
[Certiflight-1.7B](https://huggingface.co/Apheironn/Certiflight-1.7B), which calculates in text.

**Its answers are not verified and must not be used for design, certification, flight planning or operation.** It is a research model. On
real exam questions 85 % of its answers are wrong, and version 1 and the untrained base model do better there.

Code, data generator, verifier and full reports: [github.com/Apheironn/certiflight](https://github.com/Apheironn/certiflight).

## Results

Accuracy in %, 1,000 generated problems per row, greedy, non-thinking mode. An answer is right if value and unit are within 1 % of the reference (2 % for
combined and some atmosphere problems). Brackets: 95 % confidence interval.

| Problems | Qwen3-1.7B, text | Certiflight-1.7B, text | **This model** | Qwen3-8B-FP8, code |
|---|---|---|---|---|
| 25 trained types, new numbers | 16.3 | 74.4 | **98.1 (97.2–98.9)** | 54.1 |
| 7 pairs of formulas, never trained | 0.9 | 34.3 | **67.2 (64.3–70.1)** | 24.8 |
| Chains of 3 or 4 formulas, never trained | 0.3 | 23.8 | **84.6 (82.3–86.8)** | 25.8 |
| 4 held-out types | 0.7 | 6.4 | **34.3 (31.4–37.3)** | 20.0 |

8B on the pairs and chains: first 500 problems.

| The 25 trained types in other forms (500 problems each) | Certiflight-1.7B, text | **This model** | Qwen3-8B-FP8, code |
|---|---|---|---|
| Phrased as in training | 73.4 | **98.4** | 53.4 |
| With irrelevant values added | 67.2 | **91.8** | 50.4 |
| Reworded | 64.8 | **76.4** | 50.4 |
| Reversed: result given, an input asked | 56.4 | **62.4** | 48.2 |

| 133 real exam questions (GATE), mean of 8 samples | Accuracy |
|---|---|
| Qwen3-1.7B, text | 20.5 (15.2–26.0) |
| Certiflight-1.7B, text | 21.8 (16.4–27.5) |
| **This model** | **15.0 (9.9–20.4)** |
| Qwen3-8B-FP8, text | 48.1 (41.2–55.3) |

## Use

Use the exact system prompt the model was trained with, switch thinking mode off, and run the program it writes. With vLLM:

```bash
vllm serve Apheironn/Certiflight-1.7B-code --served-model-name certiflight --max-model-len 4096 --generation-config vllm
```

```python
from openai import OpenAI
from certiflight.prompts import SYSTEMS              # github.com/Apheironn/certiflight
from certiflight.sandbox import extract_code, run_code

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
reply = client.chat.completions.create(
    model="certiflight", temperature=0, max_tokens=3072,
    messages=[{"role": "system", "content": SYSTEMS["code_si"]},
              {"role": "user", "content": "What is the stall speed in level flight of a 21600 kg aircraft "
               "(wing area 143 m², CLmax 1.3) at an ISA altitude of 440 m? Give the stall speed in m/s."}],
    extra_body={"chat_template_kwargs": {"enable_thinking": False}})
text = reply.choices[0].message.content
print(text)
print(run_code(extract_code(text), mode="code_si").stdout)   # ANSWER: ... m/s
```

**The program is model output: run it only in isolation.** `run_code` runs it on Linux without network and without access to your files. It also defines the
constants the prompt promises (`g0`, `R`, `gamma`, `T0`, `p0`) and the functions of `math`; without them many programs stop with an error.

State all values with units and name the unit you want. The repository also has an MCP server that samples 8 programs and reports how many agree.

## Known limits

* **Its skill is partly tied to the wording of the training questions.** Training had three wordings per type and one direction. Reworded, the same calculations drop from 98 to 76 %,
  asked in reverse to 62 %. Altitude from a given air density: 0 of 20.
* **Formulas outside the 25 trained types are mostly missing.** This is one reason why real exam questions fail. The model does not say so; it writes a program with a wrong formula.
* **It can be unanimous and wrong.** When 8 of 8 samples agree, the answer is right in 99 % of cases on trained types (933 of 938) and in 96 % on new pairs (540 of 560), but
  on three held-out types only in 12 of 315 cases. Agreement does not detect a problem outside its range.
* **Combinations differ.** New pairs range from 1 % (propeller range from a drag polar) and 7 % (delta-v of a second burn) to 100 % (turn rate from Mach number). Of the
  34.3 % on held-out types most comes from one, Breguet range at a given Mach number (86 %); stall speed in a banked turn is at 4 %, and its right answers are luck.
* It never says that a value is missing. Asked an incomplete question, it makes one up or leaves it out.
* Tested only on English. The generated problems have a few phrasings per type and all values given. Other abilities of the base model may have got worse.
* Not quantised or tested in other formats. Version 1 lost 3 to 5 points with FP8 and 4-bit GPTQ.

## Training

1. **Distillation on programs.** 8,030 training problems whose solutions the verifier had accepted, rewritten as Python programs by Qwen3-8B-FP8 and
   run and checked again. The solutions come from the 8B model and from an intermediate text model of this project. LoRA (r 32), 2 epochs, from Qwen3-1.7B.
2. **GRPO** on 7,200 other training problems, half single, half combining two formulas (14 pairs), 8 programs each, 450 steps, LoRA (r 32). The reward is 1 if
   the printed answer passes the verifier, with small penalties for an unreadable answer or a missing unit.

The two trainings took about 6 GPU hours on one RTX 5080 (16 GB), after about 8 for the intermediate text model. The weights here are the merged model in bf16. No test problem and
no exam question was used in training. The training answers and the test programs were searched for reward hacking; none was found.

## Licence

Apache 2.0, as for the base model. Changes to the original: the weights were fine-tuned as described above.
