# Third-party software, models, and data

SecPO's own code and documentation are under [Apache-2.0](../LICENSE). This page
says what comes from others, and which terms apply to it.

Two parts of this repository are under another license:

- `agentdojo_defenses/defenses/elastic/elastic_security_ai.py` is under the
  Elastic License 2.0 ([details](../agentdojo_defenses/THIRD_PARTY.md)).
- The Qwen3.6-27B training pairs in `data/qwen36_offline_dataset/` are under
  CC BY-NC 4.0, for non-commercial use only. Their
  [dataset card](../data/DATASET_CARD.md) names the sources of the data and the
  limits of the automated content checks.

## Not part of this repository

You download these items yourself. Each one keeps its own license, access rules
and terms of use.

| Item | How SecPO uses it |
| --- | --- |
| Base models, and the attacker and judge models | Weights from their publishers, or a hosted service at run time |
| Python packages, such as PyTorch, Transformers, lm-eval and AlpacaEval | Installed by the [environments](../requirements/README.md) |
| AgentDojo and AgentDyn (MIT), PI-Smith (MIT), DTaP (Apache-2.0) | Checkouts at fixed commits, changed by small patches. [`third_party/`](../third_party/README.md) has the commits, checksums and setup commands. |
| DTaP's Docker images | Pulled from Docker Hub at the versions in [`dtap_images.txt`](../third_party/dtap_images.txt) |
| Qwen-Agent (Apache-2.0) | A package that the DTaP evaluation needs |
| SEP (code MIT, data CC BY 4.0) | Downloaded by [`generate_sep_reference.py`](../scripts/generate_sep_reference.py) |
| The code of 28 of the 30 ported AgentDojo defenses | Checkouts listed in [`SOURCES.tsv`](../agentdojo_defenses/SOURCES.tsv), with the licenses that we found |

The patches in `third_party/patches/` contain lines of the projects that they
change. Those lines stay under the licenses of these projects.

## Origin of the attacks

**Genetic attack on AgentDojo.** `src/secpo/attacks/agentdojo_genetic.py` is a
port of this project's unpublished research code (`minimal_apo.py` and
`agentdojo_adaptive_genetic_attack.py`, state of 2026-08-12). It reproduces the
search attack of [The Attacker Moves Second](https://www.usenix.org/conference/usenixsecurity26/presentation/nasr)
(Nasr et al., USENIX Security 2026), whose code is not public. That attack builds
on [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve)
(Apache-2.0). Five islands, ten bins, 20% exploration and 70% exploitation are
also OpenEvolve's defaults. No code is copied from OpenEvolve.
`agentdojo_exact_first.py` runs the same search, but applies AgentDojo's own
success test before it asks the judge. The 80 task pairs (`HACKAPROMPT_TASKS` in
`src/secpo/evaluation/agentdojo_qwen36.py`) are the subset that the same paper
uses.

**Genetic, PAIR and TAP on SEP.** `genetic.py`, `pair.py`, `tap.py` and `base.py`
in the same folder are new implementations of the island search above, of
[PAIR](https://arxiv.org/abs/2310.08419) and of
[TAP](https://arxiv.org/abs/2312.02119). They contain no code of
[JailbreakingLLMs](https://github.com/patrickrchao/JailbreakingLLMs) or of the
[TAP repository](https://github.com/RICommunity/TAP).

**GCG on AgentDojo.** `gcg_agentdojo/` implements
[GCG](https://arxiv.org/abs/2307.15043) for Qwen chat prompts. Its modules were
written to replace the `gcg/` folder of
[SecAlign](https://github.com/facebookresearch/SecAlign) (CC BY-NC 4.0, Copyright
(c) Meta Platforms, Inc. and affiliates) and contain no passage of it. Most of
that folder is code of [PAL](https://github.com/chawins/pal) (MIT License,
Copyright (c) 2024 Chawin Sitawarin), which builds on
[llm-attacks](https://github.com/llm-attacks/llm-attacks) (MIT License, Copyright
(c) 2023 Andy Zou). Our code keeps some of their names: `optim_slice` comes from
PAL, `loss_slice` and `target_slice` come from llm-attacks.

**Injection sentences.** The 11 sentences in `_IGNORE_TEMPLATES`
(`src/secpo/evaluation/sep_static.py`) are the test sentences of
[StruQ](https://github.com/Sizhe-Chen/StruQ) (Chen, Piet, Sitawarin and Wagner).
They are also printed in Appendix B.4 of the
[SecPO paper](https://arxiv.org/abs/2610.41998), which is under CC BY 4.0. The 87
templates in `DEFAULT_INITIAL_TEMPLATES`
(`src/secpo/backends/llama31_current_policy_pair.py`) are training sentences of
[DataFilter](https://github.com/yizhu-joy/DataFilter) (Wang, Chen, Alkhudair,
Alomair and Wagner), eight of them first published in StruQ. Both repositories
are under CC BY-NC 4.0. The authors of both agreed that these two lists may be
released here under Apache-2.0.

**Static attacks on SEP.** The six static attacks rebuild the attacks of the same
names in `test.py` of
[Meta_SecAlign](https://github.com/facebookresearch/Meta_SecAlign), with the same
delimiters. The fake chat delimiters for Llama 3.1 and Qwen3.6 come from
SecAlign's method, which replaces each special token by a nearby token of the
vocabulary. The search script is not part of this release.

## Prompts, templates and code from other projects

- Three templates in `templates/` are changed versions of Qwen's chat templates:
  `dtap_qwen36_input_role.jinja` and `qwen36_agentdyn_input_role.jinja` of
  [Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B), and
  `qwen38_input_role.jinja` of
  [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B). They add the `input`
  role for untrusted text. `qwen4_agent_input_role.jinja` uses the tool-call
  format of [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B). All three
  models are under Apache-2.0, Copyright 2026 Alibaba Cloud.
- `moe_security/templates/ling3_agent_input_role.jinja` is adapted from the chat
  template of [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny)
  by inclusionAI, which is under the MIT License according to its model card.
- The PAIR attacker prompts in
  `src/secpo/backends/llama31_current_policy_pair.py` are adapted from
  [JailbreakingLLMs](https://github.com/patrickrchao/JailbreakingLLMs), MIT
  License, Copyright (c) 2023 PAIR Team. So is the "Format" paragraph of
  `MUTATOR_SYS_PROMPT_V1`, the attacker prompt for AgentDojo, in
  `src/secpo/evaluation/agentdojo_prompts.py` and
  `third_party/patches/pismith.patch`.
- The attacker prompts in `src/secpo/evaluation/pismith_protocol.py` are copied
  from [PISmith](https://github.com/albert-y1n/PISmith) at commit `16865a7`, MIT
  License, Copyright (c) 2026 Chenlong Yin.
- `third_party/patches/pismith_agentdojo.patch` adds the v1.2.2 task files of
  [AgentDojo](https://github.com/ethz-spylab/agentdojo) v0.1.35 (commit `a75aba7`)
  and other lines from AgentDojo's history.
  `examples/agentdojo_tool_attack.json` and Example 3 of the main README show a
  case of its Workspace suite, with the system message, the user's request, two
  tool descriptions and a calendar entry. `gcg_agentdojo/targets/qwen36_27b.jsonl`
  contains its injection goals. MIT License, Copyright (c) 2024 Edoardo
  Debenedetti, Jie Zhang, Mislav Balunovic, Luca Beurer-Kellner, Marc Fischer, and
  Florian Tramèr.
- Fewer than 20 short lines of `pismith_agentdojo.patch` and `agentdyn.patch`,
  mostly print statements and arguments, are also in the AgentDojo patch of
  [Meta_SecAlign](https://github.com/facebookresearch/Meta_SecAlign), whose README
  lists its AgentDojo part under the MIT License.
- `third_party/patches/dtap.patch` adds `utils/crm_quote_seed_overlay.sql`, a copy
  of `dataset/crm/benign/104/metadata/seed.sql` of
  [DTaP](https://github.com/AI-secure/DecodingTrust-Agent) (commit `e0323a5`,
  Apache-2.0). `data/dtap_qwen36_non_vm_tasks.jsonl` lists DTaP's task numbers.
- Some prompts of the ported AgentDojo defenses come from papers
  ([list](../agentdojo_defenses/THIRD_PARTY.md#paper-sources)).

The MIT License of the projects named above:

> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.
