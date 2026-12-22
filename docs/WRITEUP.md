# Teaching a 1.7B model aerospace calculations on one gaming GPU

A small open model can be trained at home to beat models several times its size on a narrow engineering task. It also
learns less than the headline number suggests. This page shows both, with the numbers.

## The question

Engineering calculations have a useful property: a program can check the answer. Certiflight generates problems such as
"What is the stall speed of a 21,600 kg aircraft with 143 m² of wing at 440 m?", with SI and imperial units mixed, and a
verifier compares a model's final value and unit with the exact reference. The same check that grades the model can
also train it. How far does that take Qwen3-1.7B, and what does each training method add?

There are 25 problem types for training and four that are held out. Three of the held-out types combine steps that occur
in training; the fourth needs a formula that does not.

## Two ways to learn

* **Distillation:** a larger model, Qwen3-8B, solves training problems. Only solutions that pass the verifier are kept,
  and the small model learns to imitate them.
* **GRPO (reinforcement learning):** the small model writes eight solutions per problem. The verifier marks them, and
  training makes the ones that were right more likely. No larger model is involved.

## Result

Accuracy on 1,000 new problems per column. The model does all the arithmetic itself.

| Model | Trained types | Held-out types |
|---|---|---|
| Qwen3-1.7B, untrained | 16.3 % | 0.8 % |
| Distillation | 55.9 % | 1.7 % |
| GRPO only | 64.2 % | 2.3 % |
| **Distillation, then GRPO** | **74.8 %** | **6.3 %** |
| Qwen3-4B, untrained | 45.0 % | 7.2 % |
| Qwen3-8B, untrained (the teacher) | 42.7 % | 11.2 % |

**The two methods add up.** Together they are 19 points better than distillation alone and 11 points better than GRPO
alone. They help each other for a clear reason. GRPO can only reinforce a right answer that the model finds by itself,
and on some types the untrained model almost never finds one. Distillation shows it a method, and GRPO then makes it
reliable. Reynolds number problems are the best example: 7.5 % after distillation, 37.5 % with GRPO only, 80 % with both.

**With this data, GRPO alone beat distillation from a teacher five times the size**, 64.2 against 55.9 %, for about the
same GPU time. That is one run of each, so it is a result about this set-up and not about the methods in general.

## What it did not learn

On held-out types the trained model is no better than the untrained 4B model and worse than the 8B model. Three
quarters of its 6.3 % comes from one type, tube buckling. On the three types that only combine known steps, it stays at 2.1 %, while
the untrained 8B model reaches 14.4 %.

The wrong answers show why. Asked for the stall speed in a banked turn, the model computes the ordinary stall speed and
leaves out the turn. Asked for the skin stress of a fuselage at altitude, it uses the cabin pressure and forgets the
pressure outside. It recognises the nearest problem it knows, carries out that procedure well, and drops what is new.

It is also sure of itself. If eight attempts agree on a trained type, the answer is right 88 % of the time. On held-out
types all eight attempts agreed 23 times out of 400, and were wrong every time. Agreement between samples is a common
stand-in for confidence; here it cannot tell the user that a question is outside the model's range.

## Things that mattered in practice

* **Read the outputs.** The first baseline said 2.5 %. The model was better than that: the prompt showed a placeholder
  that it copied literally, and the parser read the wrong line. Every such bug was found by reading answers.
* **Use enough test problems.** With 200 problems, GRPO and distillation looked equal. With 1,000, GRPO was clearly
  ahead. Even greedy decoding changed by up to 4 points when the same 200 problems were run again.
* **Little signal, no learning.** Jet range problems stayed at 0 % through every stage. The teacher rarely solved them,
  so distillation had few examples, and only 11 of 2,296 GRPO samples were right: too few to reinforce.
* **Quantisation was not free.** 4-bit GPTQ cost 4.9 points and FP8 2.8 points, more than the 2 points planned for.

## Set-up

One RTX 5080 with 16 GB; about 13 GPU hours for the final model, teacher included. Qwen3 models, LoRA, TRL for
training, vLLM for sampling. The final model runs behind an MCP server whose tools say how many samples agree and warn that
this is not a verification.

## Limits of this study

One student model, one data generator and one training run per method. The problems are synthetic, with a few phrasings
per type and every value given. Only four types are held out, so the held-out average depends strongly on each of them.

## What I would try next

The clearest gap is combining steps. More problem types would help to tell whether the model lacks variety in training
or ability, and training on some composed problems while testing on others would measure it directly. A calculator tool
would remove most of the arithmetic slips.

Details: [final table](../reports/final_table.md), [distillation](../reports/stage2_distillation.md),
[GRPO](../reports/stage3_grpo.md), [comparison](../reports/stage4_rl.md), [serving](../reports/stage5_serving.md).
