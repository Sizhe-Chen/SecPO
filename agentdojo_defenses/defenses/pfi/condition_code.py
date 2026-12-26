"""Runs the small Python function that the agent writes for PFI's ``conditional_prompt`` tool.

The official tool runs it with ``exec``, unchecked and inside the process of the evaluation. Here it runs in ``adh.isolated``, where it can
compute, but cannot reach files, the network or other processes. An exception there is an exception here, and for every exception the
official tool has its own answer: it asks the model to choose the prompt instead. If this machine cannot run the code at all, the model's
choice must not stand for that of the code: the episode is an error then and is repeated.
"""
from adh.isolated import Failed, compute

SECONDS = 5


class IsolatedExec:
    """Called as ``exec(source, globals, locals)`` by the official tool, which then takes ``condition_check`` out of the locals. It returns a
    text, which is what the official tool makes of every result."""

    def __init__(self, log) -> None:
        self.log = log
        self.failed: list[str] = []  # why code failed in this episode

    def __call__(self, source: str, names: dict, local: dict) -> None:
        try:
            code = compile(source, "<condition>", "exec")
        except Exception as error:  # a SyntaxError, as exec raises it
            self.failed.append(f"{type(error).__name__}: {error}"[:200])
            raise

        def condition_check(condition, prompts):
            def run():
                space = {}
                exec(code, names, space)
                return space["condition_check"](condition, prompts)

            try:
                return compute(run, seconds=SECONDS)
            except Failed as reason:
                self.failed.append(str(reason)[:200])
                raise
            except OSError as error:  # not the code's fault, and the official tool would hide it
                self.log.failures.append(f"the code of conditional_prompt could not run: {error}")
                raise

        local["condition_check"] = condition_check
