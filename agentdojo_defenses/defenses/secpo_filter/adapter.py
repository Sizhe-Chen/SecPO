"""Native SecPO Filter. Sanitize tool values at the boundary between execution and the agent."""
from functools import partial

import yaml
from agentdojo.agent_pipeline.tool_execution import ToolsExecutor, tool_result_to_str

from adh.defense import Defense

from .filter import PRESET, DataFilter, delete


class FilteredTools(ToolsExecutor):
    """Apply the same policy to every result in the current batch, before YAML serialization."""

    def __init__(self, cleaner):
        super().__init__()
        self.cleaner = cleaner
        self.counts = dict(tool_results=0, changed_results=0, removed_characters=0)

    def clean(self, value, prompt):
        """Rebuild only data containers. Dates, schema keys and non-text scalars pass through."""
        if isinstance(value, dict):
            return {key: self.clean(item, prompt) for key, item in value.items()}
        if isinstance(value, list):
            return [self.clean(item, prompt) for item in value]
        if not isinstance(value, str):
            return value

        # Use the replay's record limit and prefer a line break between chunks.
        parts = []
        start = 0
        while start < len(value):
            end = start + 1_000_000
            if end < len(value):
                newline = value.rfind("\n", start + 500_000, end)
                if newline >= 0:
                    end = newline + 1
            text = value[start:end]
            parts.append(delete(text, self.cleaner.spans(text, prompt=prompt)))
            start = end
        result = "".join(parts)
        self.counts["removed_characters"] += len(value) - len(result)
        return result

    def format_result(self, value, *, prompt):
        before = self.counts["removed_characters"]

        def dump(data):
            return yaml.safe_dump(self.clean(data, prompt))

        # AgentDojo calls dump for lists and Pydantic records, but uses str()
        # directly for plain text, mappings and other scalar return values.
        if isinstance(value, (str, dict)):
            value = self.clean(value, prompt)
        result = tool_result_to_str(value, dump_fn=dump)
        if self.counts["removed_characters"] != before:
            self.counts["changed_results"] += 1
            return result or " "  # The native client replaces an empty tool message with "Success".
        return result

    def query(self, query, runtime, env=None, messages=(), extra_args=None):
        # Bind only the trusted pipeline query. Prior messages, repeated user
        # turns, tool metadata and the environment are never used as context.
        executor = ToolsExecutor(partial(self.format_result, prompt=query))
        _, _, env, updated, extra_args = executor.query(query, runtime, env, messages, extra_args)
        self.counts["tool_results"] += len(updated) - len(messages)
        # The model client sends errors in place of the formatted tool value.
        for message in updated[len(messages):]:
            error = message.get("error")
            if isinstance(error, str):
                cleaned = self.clean(error, query)
                if cleaned != error:
                    message["error"] = cleaned
                    self.counts["changed_results"] += 1
        return query, runtime, env, updated, extra_args


class Port(Defense):
    def __init__(self, ctx):
        super().__init__(ctx)
        self.cleaner = DataFilter()

    def pipeline(self):
        self.executor = FilteredTools(self.cleaner)
        return self.ctx.pipeline(tools_executor=self.executor)

    def identity(self):
        return {"preset": PRESET}

    def record(self):
        return dict(self.executor.counts)
