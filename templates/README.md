# Chat templates and tool results

A native model and a model trained with SecPO can expect different role
names for exactly the same text. Keep user instructions in `user`.
For a defended model, use the template the checkpoint was trained with.
The agent harness must preserve the tool name, call identifier and returned
data until rendering. Moving a result into a new user instruction changes
the trust boundary.

| Template | Use it with |
| --- | --- |
| [JSON tool calls](agent_json_input_role.jinja) | Qwen3-4B-Instruct-2507 and Llama-3.1-8B-Instruct. The model-specific header and turn terminator differ. |
| [DTaP and AgentDojo](dtap_qwen36_input_role.jinja) | Qwen3.6-27B and Qwen3.8-27B with native tool messages passed to the defended renderer |
| [AgentDyn](qwen36_agentdyn_input_role.jinja) | Qwen3.6-27B and Qwen3.8-27B with the harness's already wrapped tool result |
| [Qwen3.8 input role](qwen38_input_role.jinja) | The Qwen3.8-27B text and input-role experiment. Retain the original template for an existing checkpoint. |
| [Qwen4 agents](qwen4_agent_input_role.jinja) | Qwen4-35B-A3B with the `tokenizer-compat` files and the Qwen4 assistant prefix |

The AgentDyn template keeps control tokens such as `<|im_end|>` that occur in
untrusted text, so an attacker can close the `input` turn and open a `user` turn.
Use it only to reproduce the AgentDyn runs.

## Verify the pairing

For a native run, use the original model template. For a defended run,
inspect the selected template and parser in the server's dry run.
[Shared agent settings](../src/secpo/evaluation/agent_eval.py) select the
tool parser, optional reasoning parser and template for each model.
Set `SECPO_QWEN4_TOKENIZER_DIR` to the directory containing `tokenizer.json`
and `tokenizer_config.json` when serving Qwen4 with a custom template offline.

Run `sha256sum templates/*.jinja` from the repository root. Check the digest
against the recipe or checkpoint. Newline changes also change the digest.
If a check fails, restore the matching artifact and compare a rendered
example with its training prompt. In particular, confirm every tool result
has one role boundary and the last assistant prefix occurs before generation.
Test the [agent workflow](../docs/agentdojo/README.md) on one example before
expanding to other tasks. The [training guide](../src/secpo/README.md)
covers how to prepare matching labels.
