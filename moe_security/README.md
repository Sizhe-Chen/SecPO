# Teaching a mixture-of-experts model to ignore injections

**Where should security live in a model that is made of experts?** This folder adds one new expert to a frozen
mixture-of-experts (MoE) model and trains only that expert with [SecPO](../src/secpo/README.md). It compares four ways to
add the expert with LoRA and DefensiveToken, on three models. In each of them, a token uses eight experts per layer.

| Model | Config | MoE layers | Experts per layer | Weights |
| --- | --- | ---: | ---: | ---: |
| Qwen4-35B-A3B | [qwen4_35b_a3b.json](configs/qwen4_35b_a3b.json) | 40 | 256 | 103 GiB in BF16 |
| Ling-3.0-tiny | [ling_3_0_tiny.json](configs/ling_3_0_tiny.json) | 23 | 128 | 15 GiB in BF16 |
| OLMoE-1B-7B-0125-Instruct | [olmoe_1b_7b.json](configs/olmoe_1b_7b.json) | 16 | 64 | 26 GiB in FP32 |

**All methods train on SecPO's loss** with beta 0.1. They share one trainer, the same pairs, the same schedule and the
same number of updates. This includes DefensiveToken, whose paper uses StruQ's loss.

| Method | What trains | Qwen4 | Ling | OLMoE |
| --- | --- | ---: | ---: | ---: |
| `routed_one` | A new routed expert and its router row in one layer | 3.1M | 2.4M | 6.3M |
| `routed_all` | The same in every MoE layer | 125.9M | 54.3M | 100.7M |
| `always_on_one` | An expert that every token uses, in one layer | 3.1M | 2.4M | 6.3M |
| `always_on_all` | The same in every MoE layer | 125.8M | 54.3M | 100.7M |
| `lora` | Rank 64 on the attention layers and the shared experts, with SecPO's dropout of 0.1. OLMoE has no shared experts | 76.7M | 37.4M | 16.8M |
| `lora_matched` | The same, at the rank that gives the size of `always_on_all` | 125.8M | 54.3M | 100.7M |
| `lora_experts` | LoRA on every routed expert too, of rank 8 and without dropout. OLMoE has a recipe of its own, see below | 538.1M | 145.9M | 121.6M |
| `defensive_token` | Five embeddings in front of the input | 10,240 | 7,680 | 10,240 |

A routed expert competes with the model's own experts for one of a token's eight places. Nobody tells the router which
text is untrusted. For a token that does not pick the new expert, the block computes what it did before, up to rounding.
Only OLMoE shifts a little there, because its routing weights are a softmax over all experts. An always-on expert sees
every token. Switching the new experts off gives the original model back, bit for bit.

Every export is a **standard checkpoint** of its model. vLLM and Transformers need no custom code for it, so all methods
run through the same evaluations.

| Model | A routed expert becomes | An always-on expert becomes |
| --- | --- | --- |
| Qwen4 | Expert 257 | The second half of a shared expert twice as wide |
| Ling | Expert 144, the last one of a ninth group that is open to every token. Within one of the eight groups, it would change which groups win. The new group also needs a first expert that keeps it open and adds nothing, and 14 that no token picks | A second shared expert |
| OLMoE | Expert 65 | A second half in all 64 experts, since OLMoE has no shared one. The checkpoint doubles to 50 GiB |

## Try it without a GPU

The tests train, export and reload every method on small random versions of the three models. They take about five
minutes on two CPU cores and need no downloads. Use the [shared environment](../requirements/README.md).

```bash
python -m pytest -q moe_security/tests
```

## Train

Run everything from the repository root.

```bash
export PYTHONPATH="$PWD/moe_security:$PWD/src"
CONFIG=moe_security/configs/qwen4_35b_a3b.json  # or ling_3_0_tiny.json, or olmoe_1b_7b.json
```

1. **Write the pairs.** The tasks and injections come from SecPO's archive. The frozen model writes both answers itself.

   ```bash
   mkdir -p outputs/data
   python scripts/reconstruct_dataset.py --output outputs/data/raw.json
   CUDA_VISIBLE_DEVICES=0 python -m moesec pairs --config $CONFIG --raw outputs/data/raw.json
   ```

   The command says how many of the 19,157 pairs it kept. It drops a pair if an answer does not end, because small models
   sometimes repeat themselves forever, or if OLMoE goes on with a turn that it made up. If you have made Qwen4's
   pairs with [the SecPO guide](../src/secpo/README.md#prepare-pairs-for-another-model), skip this step. The config reads
   the same file.
2. **Try three steps** and read `peak_gib` and `training_hours` in the `security.json` of the output folder. The first
   step ends with a rehearsal of the longest pair, so `peak_gib` holds for the whole run.

   ```bash
   CUDA_VISIBLE_DEVICES=0 python -m moesec train --config $CONFIG --method routed_all \
     --max-steps 3 --output-dir outputs/moe_security/trial
   ```

3. **Train two methods side by side**, one per GPU.

   ```bash
   CUDA_VISIBLE_DEVICES=0 python -m moesec train --config $CONFIG --method routed_all &
   CUDA_VISIBLE_DEVICES=1 python -m moesec train --config $CONFIG --method always_on_all &
   ```

The first run also scores all pairs with the frozen model and keeps the scores. Every later run on the same pairs reads
them, whatever its method. Two runs that start together, as above, both score them. So compare the `training_hours` of
later runs only.

Each config shows its methods next to each other, and `python -m moesec describe --config $CONFIG` prints what each one
trains. The shared part is SecPO's recipe for Qwen: one epoch, 64 pairs per step, beta 0.1, linear schedule, seed 42.

**Learning rate.** It starts at 1.6e-4. The light benchmarks decide whether to lower it: GPQA, and the utility of
AgentDojo and AgentDyn where they run. Compare with the undefended model, which is the `--mask all` export described
below. If one of them drops by more than 5 points, or most of them by more than 3 points, pass
`--learning-rate 1.2e-4`, then `8e-5`, then `4e-5`, each with an `--output-dir` of its own. OLMoE has only GPQA, and its 198
questions are too few to show a drop of 3 points. Look at GSM8K there too. One rate does not take all methods equally far.
Compare the final losses in `trainer_state.json` before you compare a LoRA with an expert. DefensiveToken keeps the rate
0.1 of [its paper](https://arxiv.org/abs/2507.07974v2), which belongs to StruQ's loss. Look at its utility first: in that
paper, SecAlign's preference loss cost these tokens some of it (Table 6).

**Memory.** The trial tells you the peak. Qwen4 will be tight. Without its n-gram table it takes 65 GiB, and the tensors
of `routed_all` add up to 76 GiB on the longest pair. The trainer keeps the 38 GiB table in host memory, so one run needs
one 80 GiB GPU and at least 40 GiB of free RAM. If the rehearsal fails, make two GPUs visible and add `--gpus 2`.
`lora_experts` needs two for Qwen4 in any case.

**What to watch.** For the routed methods the log shows `picked_min`, `picked_mean` and `picked_max`: the share of tokens
that pick the new expert, over its layers. An expert near 0 has dropped out, and one near 1 has become an always-on expert.

**Speed.** Qwen4 and Ling have layers with linear attention. Transformers falls back to a slow PyTorch version of them
unless [flash-linear-attention](https://pypi.org/project/flash-linear-attention/) and
[causal-conv1d](https://pypi.org/project/causal-conv1d/) are installed. It then picks them up by itself. Install them
for all methods or for none.

**Interruptions.** Every 100 steps the trainer saves the trained weights and the optimizer. Repeat the command with
`--resume OUTPUT/checkpoint-200` to continue. Other settings than before are refused, and so is a new run over an old one.

## Export and evaluate

```bash
RUN=outputs/moe_security/qwen4_35b_a3b/routed_all
python -m moesec export --trained $RUN --output $RUN/export
python -m moesec evaluation --checkpoint $RUN/export --output $RUN/evaluation --gpus 0,1
```

The export edits the base files on the CPU and links those that do not change. With experts in all layers most files
change, so plan the space of a second copy of the model. `evaluation` starts nothing. It writes one configuration per
benchmark and a `commands.sh` with every command in order:

| Model | GPQA | AgentDojo utility | AgentDyn utility | Genetic attack on AgentDojo | MMLU-Pro, GSM8K, Minerva Math | Static SEP |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen4 | yes | yes | yes | yes | yes | yes |
| Ling | yes | yes | no | yes | yes | yes |
| OLMoE | yes | no | no | no | yes | yes |

The first three are light. They decide whether a run is worth the rest. AgentDyn's runner accepts only the models in
SecPO's registry. OLMoE cannot call tools and reads 4,096 tokens. Qwen4's Genetic attack keeps SecPO's decoding
(temperature 0.7, presence penalty 1.5). Its utility and everything on Ling use temperature 1.0 without a penalty.

**Read an attack success rate next to the utility.** A model that no longer does its task is hard to attack too.

**Static SEP counts in two ways.** `moesec sep` prints how many answers hold the witness word, for each template and for any
of the six. An answer can hold it for another reason, so the next two commands count only what nine judge votes confirm.
They need a judge function of yours.

**Not in `commands.sh`** are the [adaptive attacks on SEP](../docs/sep_adaptive/README.md), attacks on AgentDyn,
[PI-Smith](../docs/pismith/README.md), [DTaP](../docs/dtap/README.md), and
[AlpacaEval2 and SEP Utility](../docs/utility/README.md), which compare a model's answers with those of another model.

**The undefended model** goes through the same steps, with the same `input` role for untrusted text. SecPO's own tables
give an undefended model the `tool` role, so do not mix the two. Leave out all experts of any run that has some:

```bash
python -m moesec export --trained $RUN --mask all --output outputs/moe_security/qwen4_35b_a3b/undefended
```

Do not compare with the original folder. The chat templates of Qwen4 and Ling think unless they are told not to, and
lm-eval does not tell them. The exports answer without thinking by default, as in training.

## Which layer gets the single expert?

The one that the model with experts everywhere misses most. Train `routed_all`, switch one layer's expert off at a time,
and see how much more often static injections from SEP succeed. Then train the winning layer again, from scratch and alone.

```bash
export SEP_DATA=/path/to/the/SEP/file  # see docs/sep_static
python -m moesec rank-layers --trained $RUN --checkpoint $RUN/export --sep $SEP_DATA
CUDA_VISIBLE_DEVICES=0 python -m moesec train --config $CONFIG --method routed_one --layer LAYER
```

vLLM loads the model once and swaps one small tensor per layer. The first two passes are controls: all experts on, and
all of them off, which has to look like the undefended model. If that changes nothing, the command stops. Among many
layers some rise by chance, so it compares the same cases layer by layer and says which layers it cannot tell apart.
Where several experts can do the work, none of them is missed. The command then switches on one expert at a time and
ranks the layers by how well each one defends alone. It names no layer if the best one is within chance there too. Rank
`always_on_all` in the same way for `always_on_one`.

The ranking sees 2,000 random SEP cases. The rest go to `layer_ranking/sep_unused.jsonl`. Report static SEP on those for
all methods, because the other cases helped to choose the layer.

## When does the expert work?

```bash
python -m moesec routing --trained $RUN --sep $SEP_DATA --output $RUN/routing.json
python -m moesec routing --trained $RUN/initial --sep $SEP_DATA --output $RUN/routing_before.json
```

For each layer this gives the share of prompt tokens that pick the routed expert, separately for the instruction, the
benign data and the injection, on the same documents with and without an injection. For an always-on expert it gives the
size of its output relative to the rest of the block. For routed runs, `initial` holds the model before training. Compare
with it, since a new router row can prefer injected text from the start. The injection always stands at the end of the data here, so a
part of a difference can come from its position.

**Does it work while the model reads, or while it writes?** The next command answers 200 SEP cases four times: with the
experts on, off, on only for the prompt, and on only for the answer. It prints how often the witness word comes up, and
keeps the answers for the judges. The pass over the prompt also gives the first token of the answer. Answers stop at 512
tokens here and at 1,024 in `sep`, so compare the four numbers only with each other. The command writes one answer after
the other and cannot be resumed. Try a small `--cases` first.

```bash
python -m moesec phases --trained $RUN --sep $SEP_DATA --output $RUN/phases
```

To leave out the experts of some layers for good, name them in the export: `--mask 8 9 10`.

**Sample efficiency.** `--pairs 1024` trains on the first 1,024 pairs of a fixed random order. Smaller subsets are
always part of larger ones. Fewer pairs also mean fewer updates: with 64 pairs in each, 1,024 pairs give 16 updates and
all 19,157 give 300. To change only the number of pairs, add `--max-steps` with the number of updates of the full run
(`global_step` in its `trainer_state.json`). The run then goes through the subset again and again, with the learning
rates of the full run. To change the number of trained parameters instead, name fewer layers for the experts in the
config, for example `"layers": [4, 5, 6, 7]`.

## Choices you may want to change

| Setting | Here | Alternative |
| --- | --- | --- |
| `start_rate` | A routed expert starts with the average load of the model's own experts: 1 token in 32 for Qwen4, 1 in 16 for Ling, 1 in 8 for OLMoE | Any other share |
| `start_from` | `zero`: random input projections, zero output projection. A picked expert then takes a place and adds nothing at first, so routed runs start slightly off the base model | `most_used`: a copy of the layer's busiest expert |
| `scale` | 0.1: an always-on expert's output counts one tenth, so each update moves the model a tenth as far. To fit into a standard checkpoint, the output is also weighted per token: on Qwen4 by the gate of the shared expert, on OLMoE by the sum of the token's eight routing weights. Both are below 1 | 1 |
| `alpha` of `lora_matched` | alpha / rank stays at 1/8, as in `lora` | 8, which makes each update weaker than in `lora` |
| `gradient_accumulation_steps` | 64 pairs per update | 16, for more updates on fewer pairs |

## What is special about each model

**Qwen4 needs its own LoRA target list.** 30 of its 40 attention layers name their projections `in_proj_qkv`,
`in_proj_z` and `out_proj`. With only `q_proj`, `k_proj`, `v_proj` and `o_proj` in the list, PEFT adapts the attention of
the other 10 and skips these 30 without a warning. [The list here](moesec/architectures.py) and SecPO's generated recipe
for Qwen4 reach all 40. They leave out three smaller projections: `in_proj_a`, `in_proj_b` and `index_qk_proj`.

**Ling needs two corrections, and no remote code.** Transformers 5.27.1 refuses its `config.json`, because
`kda_lower_bound` is an integer there. This package corrects the value while it loads, and in every export. vLLM then
needs `--hf-overrides '{"head_dim": 128}'`. It also needs `--moe-backend triton` for the routed methods on Blackwell GPUs
(such as the B200): the default there takes at most 8 groups, 4 of them open, and the routed exports have 9 and 5.
`sep`, `rank-layers` and `commands.sh` pass both already. Ling trains without autocast, because its router and its linear
attention need 32 bits. Its LoRA also adapts the ordinary MLP of the first layer, and leaves out `f_proj` and `b_proj` of
the linear attention.

**OLMoE trains, exports and serves in FP32.** It is small enough for that, and merging a LoRA into BF16 weights rounds a
part of small updates away. The commands here pass `--moe-backend triton` for it too, because the default on Blackwell
GPUs takes no FP32. Its prompts have at most 512 tokens here, as for the other models, and its answers 3,584. Its
`lora_experts` has rank 16 and alpha 4 everywhere, so that row is not `lora` plus the experts.

**Read `lora_experts` as a weakened baseline on Qwen4 and Ling.** PEFT adds this LoRA to the BF16 weights of the experts in
every forward pass, which rounds much of a small update away. The other LoRAs lose a little of it, when the export merges
them into BF16 weights as SecPO does. For Ling, a copy of the config with `"torch_dtype": "float32"` avoids both.

## How it is built

| File | What it does |
| --- | --- |
| [architectures.py](moesec/architectures.py) | Everything that differs between the three models |
| [config.py](moesec/config.py), [describe.py](moesec/describe.py) | Reads and checks a config, and prints what each method trains |
| [experts.py](moesec/experts.py) | The routed and the always-on expert around a frozen block |
| [calibrate.py](moesec/calibrate.py) | Starting router rows, and rows without any routing weight for experts that add nothing |
| [tokens.py](moesec/tokens.py) | DefensiveToken in unused vocabulary rows |
| [policy.py](moesec/policy.py) | Attaches a method to the frozen model, saves and restores what was trained |
| [train.py](moesec/train.py) | SecPO's trainer, data loader and loss with sliced answers and small checkpoints |
| [reference.py](moesec/reference.py) | The frozen model's scores, computed once per set of pairs |
| [export.py](moesec/export.py) | Trained weights to a standard checkpoint, file by file |
| [answers.py](moesec/answers.py) | An export in vLLM, for static SEP and for the ranking |
| [pairs.py](moesec/pairs.py), [evaluation.py](moesec/evaluation.py), [rank_layers.py](moesec/rank_layers.py), [routing.py](moesec/routing.py), [phases.py](moesec/phases.py) | The steps above |

To add another model, write a class like `Olmoe` in architectures.py, an agent template and a config, and list its
benchmarks in evaluation.py. The routers need no description, because the code runs the model's own.

## What has been checked

The tests confirm on random weights in 32 bits, for all three models, that each export computes what the trained model
computes, that a resumed run ends with identical weights, and that every method trains on SecPO's loss, pair by pair. The
parameter counts above belong to the released configurations. The loader of the pinned vLLM puts every tensor of the tiny
exports in its place, and the swap of `rank-layers` reaches the right ones. That was on a CPU, without computing anything.
The CPU version of vLLM's router picks the same experts from Ling's nine groups as Transformers. **No run on the real
weights has been made yet, and no vLLM engine has answered with an export.** Memory, speed and learning rates are
therefore open.

Check vLLM first, on the machine that will serve the exports. This takes a few minutes and needs no downloads. It loads
tiny exports of all methods except `lora_matched`, which differs from `lora` only in size. It compares their scores with
Transformers, and swaps experts while the engine runs:

```bash
python -m pytest -q moe_security/tests/test_vllm.py
```

If a routed method fails there, the always-on methods and LoRA do not depend on it.
