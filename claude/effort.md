# Effort levels reported by sub-agents

What each sub-agent reports as its model and effort level for the `model` and `effort` parameters
of the Agent tool of Claude Code. Created with the `record-effort` skill.

## 2026-12-19

| Requested model | Requested effort | Name | ID | Reported effort |
|---|---|---|---|---|
| sonnet | low | Sonnet 5.5 | claude-sonnet-5-5 | 4 |
| sonnet | medium | Sonnet 5.5 | claude-sonnet-5-5 | 5 |
| sonnet | high | Sonnet 5.5 | claude-sonnet-5-5 | 10 |
| sonnet | xhigh | Sonnet 5.5 | claude-sonnet-5-5 | 30 |
| sonnet | max | Sonnet 5.5 | claude-sonnet-5-5 | max |
| opus | low | Opus 5.5 | claude-opus-5-5 | 3 |
| opus | medium | Opus 5.5 | claude-opus-5-5 | 4 |
| opus | high | Opus 5.5 | claude-opus-5-5 | 8 |
| opus | xhigh | Opus 5.5 | claude-opus-5-5 | 25 |
| opus | max | Opus 5.5 | claude-opus-5-5 | max |
| haiku | low | Haiku 5.5 | claude-haiku-5-5 | unknown |
| haiku | medium | Haiku 5.5 | claude-haiku-5-5 | unknown |
| haiku | high | Haiku 5.5 | claude-haiku-5-5 | unknown |
| haiku | xhigh | Haiku 5.5 | claude-haiku-5-5 | unknown |
| haiku | max | Haiku 5.5 | claude-haiku-5-5 | unknown |
| fable | low | Fable 5.2 | claude-fable-5-2 | 8 |
| fable | medium | Fable 5.2 | claude-fable-5-2 | 10 |
| fable | high | Fable 5.2 | claude-fable-5-2 | 30 |
| fable | xhigh | Fable 5.2 | claude-fable-5-2 | 80 |
| fable | max | Fable 5.2 | claude-fable-5-2 | max |

- Sub-agent type: `report-effort`, one run per combination, except `sonnet` and `haiku` at `high`. No combination was refused.
- The main agent, for comparison: Claude Opus 5.5 (`claude-opus-5-5`), effort 4 in its own context,
  the same as the `opus` sub-agent at `medium`.
- Every sub-agent reported the requested model.
- Haiku reported `unknown` at every level.
  These are the models' own reports: `unknown` does not show whether the effort parameter had an effect.
