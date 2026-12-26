# Examples

- [`demo.py`](../demo.py) asks the undefended and the defended Qwen3.6-27B three
  attacked questions. The [main README](../README.md#demo) shows and explains them.
- [`agentdojo_tool_attack.json`](agentdojo_tool_attack.json) is the third of these
  questions, a tool call from AgentDojo with its tools.
- [`online_backend.py`](online_backend.py) replaces the attacker in a
  [smoke test of online training](../docs/TRAINING.md). It returns the attack that
  each training pair already has.
