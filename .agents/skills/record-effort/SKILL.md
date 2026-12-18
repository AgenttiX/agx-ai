---
name: record-effort
description: Record the effort level that sub-agents of each model actually receive, by starting a report-effort sub-agent for each model and effort level and tabulating what each reports. Optional argument, a model (sonnet, opus, haiku, fable) or an effort level (low, medium, high, xhigh, max); default, every model at every effort level. Use only when the user explicitly invokes /record-effort or asks to run it, never on your own initiative.
argument-hint: "[model | effort level]"
disable-model-invocation: true
---

# Record effort

The goal: a table of what each sub-agent reports as its model and effort level,
for the requested models and effort levels, so that the effect of the Agent tool's `model` and `effort`
parameters can be seen and compared over time.

## 1. Scope

Arguments: `$ARGUMENTS`

- The models are the values of the Agent tool's `model` parameter, and the effort levels the values of its `effort`
  parameter, as your tool schema lists them now (at the time of writing: `sonnet`, `opus`, `haiku`, `fable`, and
  `low`, `medium`, `high`, `xhigh`, `max`). Use the lists of your schema if they differ, and mention the difference.
- No argument: every model at every effort level.
- A model name: that model at every effort level.
- An effort level: every model at that effort level.
- Anything else: tell the user the accepted values and stop.

## 2. Run

- Start one `report-effort` sub-agent (`subagent_type: report-effort`, defined in `agents/agents/report-effort.md`)
  per combination, with the combination's `model` and `effort`, and the prompt `Report.`
- Start them all in one message, so that they run in parallel.
- If the `report-effort` type is not available in this session (e.g. `~/.claude/agents` is not linked
  to `agents/agents/` by `agx_ai/claude/setup.py`, or the session started before the file was added),
  use `general-purpose` instead, with the body of `agents/agents/report-effort.md` (without its frontmatter)
  as the prompt, and say so in the report.
- If a combination is refused (e.g. an effort level that a model does not support), record the error
  instead of retrying.
- Do not set `model` or `effort` for any other sub-agents because of this skill.

## 3. Report

Report in the chat, once every sub-agent has finished:

| Requested model | Requested effort | Reported name | Reported version | Reported effort |
|---|---|---|---|---|

- Copy each sub-agent's lines as they are, e.g. `max`, `unknown` or a number. Do not convert or interpret them in the table.
- Below the table, note in a few lines:
  - the sub-agent type used (`report-effort` or the `general-purpose` stand-in),
  - your own model and the effort level that your own context gives, for comparison,
  - any mismatches, e.g. a different model than requested, or `unknown` where other models report a value.
