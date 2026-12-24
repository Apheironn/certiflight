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
  - name: phrasing
    dtype: int64
  - name: question
    dtype: string
  - name: given
    struct:
    - name: AR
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
    - name: CLmax
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: D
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
    - name: F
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
    - name: L
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: LD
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
    - name: P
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
    - name: T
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
    - name: alpha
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
    - name: bsfc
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
    - name: d
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: dT
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: do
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
    - name: e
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
    - name: h
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: hc
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: hz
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
    - name: mp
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
    - name: p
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
    - name: r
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
    - name: t
      struct:
      - name: value
        dtype: float64
      - name: unit
        dtype: string
      - name: text
        dtype: string
    - name: w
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
  - name: tags
    list: string
configs:
- config_name: default
  data_files:
  - split: train
    path: train.jsonl
  - split: validation
    path: val.jsonl
  - split: test_id
    path: test_id.jsonl
  - split: test_ood
    path: test_ood.jsonl
---

# Certiflight v0: aerospace calculations with checkable answers

22,500 short engineering problems in English, each with one numerical answer, a unit and a tolerance, so that a program
can grade a model's reply. The problems are generated from 29 templates. Code, generator and verifier:
[github.com/Apheironn/certiflight](https://github.com/Apheironn/certiflight). Model trained on it:
[Apheironn/Certiflight-1.7B](https://huggingface.co/Apheironn/Certiflight-1.7B). Problems that join several of these formulas:
[Apheironn/certiflight-composed](https://huggingface.co/datasets/Apheironn/certiflight-composed).

| Split | Problems | Templates | With mixed units |
|---|---|---|---|
| `train` | 20,000 | 25 | 42 % |
| `validation` | 500 | the same 25 | 41 % |
| `test_id` | 1,000 | the same 25, new numbers | 43 % |
| `test_ood` | 1,000 | 4 held-out templates | 50 % |

* **Topics:** ISA atmosphere (up to 20 km), aerodynamics, aircraft performance, structures, rocket propulsion.
* **Held-out templates:** stall speed in a banked turn, Breguet range from Mach number and altitude, and fuselage hoop
  stress from cabin and flight altitude combine formulas that occur in training. Euler buckling of a tube uses a formula
  that does not.
* **Mixed units** means that at least one value or the requested answer is in ft, kt, lb, psi, slug/ft³ or similar.

## Example

```json
{"id": "test_id-000000", "template": "bolt_shear_stress", "family": "structures", "difficulty": 2, "unit_mode": "mixed",
 "question": "A lap joint transfers a load of 95.1 kN through 6 identical bolts in single shear, each with a shank diameter of 17 mm. Assuming the load is shared equally, what is the average shear stress in each bolt? Give the average shear stress in ksi.",
 "answer": {"value": 10.127973574529124, "unit": "ksi", "text": "10.13 ksi", "rtol": 0.01}}
```

`given` holds the input values as structured data; with `load_dataset`, inputs that a problem does not have are `None`. `rtol` is the accepted relative error: 1 %, or 2 % for some problems
that go through the ISA model. Answers are computed from the numbers as shown in the question.

## Grading

Use the verifier, which reads the last line that starts with `ANSWER:` and accepts compatible units:

```python
from certiflight.verify import check
check("tau = F / (n A) = 69.8 MPa\nANSWER: 69.8 MPa", item).correct  # True: 69.8 MPa is 10.12 ksi
```

## Baselines

Accuracy in %, chain of thought, greedy, non-thinking mode, all 1,000 problems per test split.

| Model | test_id | test_ood |
|---|---|---|
| Qwen3-1.7B | 16.3 | 0.8 |
| Qwen3-4B | 45.0 | 7.2 |
| Qwen3-8B-FP8 | 42.7 | 11.2 |
| Certiflight-1.7B (trained on `train`) | 74.8 | 6.3 |
| Certiflight-1.7B-code (also trained on combined problems, writes a program) | 98.1 | 34.3 |

## Limits

* Synthetic text: a few phrasings per template, all values given, no irrelevant information, no figures. A good score
  does not show that a model can handle real engineering questions.
* `test_id` measures the trained problem types with new numbers. Report `test_ood` as well.
* Only four held-out templates, so `test_ood` averages depend strongly on each one. Report them separately.
* Questions are deduplicated by text across the splits. No question is taken from a textbook or an exam.
* The formulas are textbook idealisations and must not be used for design or flight planning.
