---
license: mit
language:
- en
task_categories:
- text-generation
- question-answering
tags:
- engineering
- aerospace
- units
- reasoning
- synthetic
size_categories:
- 10K<n<100K
dataset_info:
  features:
  - name: id
    dtype: string
  - name: split
    dtype: string
  - name: template
    dtype: string
  - name: family
    dtype: string
  - name: difficulty
    dtype: int64
  - name: unit_mode
    dtype: string
  - name: question
    dtype: string
  - name: given
    struct:
    - name: Isp1
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: m1
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: mp1
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: dv
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: Isp2
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: m2
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: h
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: V
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: rho
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: m
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: S
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: AR
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: e
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: CD0
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: T
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: M
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: phi
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: A
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: L
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: b
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: hb
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: E
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: d
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: CLmax
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: k
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: c
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: TSFC
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: m0
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: mf
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: height
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: Isp
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: dv1
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: dvlast
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: n
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: eta
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: bsfc
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: mp
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: dv2
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
  - name: answer
    struct:
    - name: value
      dtype: float64
    - name: unit
      dtype: string
    - name: unit_display
      dtype: string
    - name: text
      dtype: string
    - name: rtol
      dtype: float64
  - name: edges
    list: string
  - name: tags
    list: string
configs:
- config_name: default
  data_files:
  - split: train
    path: train_comp.jsonl
  - split: validation
    path: val_comp.jsonl
  - split: test_new_pairs
    path: test_comp_new.jsonl
  - split: test_deep
    path: test_comp_deep.jsonl
---

# Certiflight composed: aerospace problems that join several formulas

12,400 short engineering problems in English. Each one needs two, three or four formulas in a row, and the value that links them is not
given in the question. A program can grade the answer. The single formulas are the 25 training types of
[Apheironn/certiflight-v0](https://huggingface.co/datasets/Apheironn/certiflight-v0). Generator, verifier and reports:
[github.com/Apheironn/certiflight](https://github.com/Apheironn/certiflight).

The set answers one question: does a model that practises some combinations of formulas also solve combinations it has never seen?

| Split | File | Problems | Content |
|---|---|---|---|
| `train` | `train_comp.jsonl` | 10,000 | 14 pairs of formulas |
| `validation` | `val_comp.jsonl` | 400 | the same pairs, new numbers |
| `test_new_pairs` | `test_comp_new.jsonl` | 1,000 | 7 other pairs; every single formula occurs in training, the pair does not |
| `test_deep` | `test_comp_deep.jsonl` | 1,000 | 19 chains of three or four formulas |

## Example

"At 5020 m in the International Standard Atmosphere, an aircraft flies at 320 kt (true airspeed). An air brake with a drag area CD*A of
0.2 m² is opened; its load is the free-stream dynamic pressure times CD*A. The load is shared equally by 4 bolts of diameter 14 mm in
single shear. Find the average shear stress per bolt. Give the average shear stress in ksi." Answer: 0.4689 ksi.

`template` names the chain, here `bolt_shear_stress(F=dynamic_pressure(rho=isa_density))`, and `edges` lists its pairs. In `test_deep` the
tag `deep_new_edges` marks chains with at least one pair that is not in the training split. `given` holds the inputs as structured data;
with `load_dataset`, inputs that a problem does not have are `None`.

## Grading

```python
from certiflight.verify import check   # github.com/Apheironn/certiflight
check("ANSWER: 0.469 ksi", item).correct
```

The accepted relative error (`answer.rtol`) is 2 %.

## Results

Accuracy in %, greedy, at most 4,096 tokens. "Code": the model writes a program that computes the answer.

| Model | test_new_pairs | test_deep |
|---|---|---|
| Qwen3-1.7B, text / code | 0.9 / 4.0 | 0.3 / 0.3 |
| Qwen3-4B, text / code (first 500) | 17.4 / 10.4 | 9.6 / 8.0 |
| Qwen3-8B-FP8, text / code (first 500) | 23.4 / 24.8 | 15.2 / 25.8 |
| Certiflight-1.7B (trained on single formulas), text | 34.3 | 23.8 |
| Certiflight-1.7B-code (trained on single formulas and `train`), code | 67.2 | 84.6 |

## Limits

* Synthetic: a few phrasings per link, all values given. A good score does not carry over to real exam questions: the model with 84.6 %
  on `test_deep` reaches 15 % on 133 questions of an official aerospace exam.
* Only 7 pairs are held out, so the average of `test_new_pairs` depends strongly on each of them. Report them separately.
* The formulas are textbook idealisations and must not be used for design or flight planning.
