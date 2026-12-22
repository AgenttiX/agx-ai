# compact-after-commit

A Claude Code mod (a plugin with a hooks module) that compacts the conversation after a Git commit,
if the context use is above a threshold (300k tokens by default).
A commit is a good point for compaction, since the finished work can then be read from the repository.

1. The mod notes when Claude makes a `git commit` with the Bash or PowerShell tool.
2. When the turn ends, it compares the context use to the threshold.
3. If the context use is at least the threshold, and the mod is active in the project, it runs `/compact`
   with instructions to keep e.g. the commit hashes, the key results and the next tasks.

## Usage
The mod is enabled for this repository in [`claude/settings.json`](../../settings.json),
which is linked to `~/.claude/settings.json`:
- `CLAUDE_CODE_PLUGIN_DIRS` in the `env` block loads the mod in every session.
  It has the paths of both `~/Git` and `~/git`, and the one that does not exist is skipped.
  The mod is not loaded on Windows, where the separator is `;` instead of `:`.
  To load it there as well, add its path to the end of the variable, after a `;`.
  The variable has no effect in the `.claude/settings.json` of a project.
- The setting `projects` limits where the mod is active.

To load the mod for a single session without these settings, run this in the repository root:
```bash
claude --plugin-dir claude/mods/compact-after-commit
```

## Settings
The settings are in `pluginConfigs` of `~/.claude/settings.json`:
```json
"pluginConfigs": {
  "compact-after-commit": {
    "options": {
      "thresholdTokens": 300000,
      "projects": ["AgenttiX/agx-ai", "~/Git/some-directory"]
    }
  }
}
```
- `thresholdTokens`: the context use in tokens from which the conversation is compacted (300000 by default).
  With `0`, it is compacted after every turn that has a commit. This is also in the `/config` menu.
- `projects`: the repositories and directories where the mod is active. If empty (the default), it is active everywhere.
  - `owner/name` is compared to the `origin` remote of the repository, regardless of the host and the case.
    It works on all computers and in all worktrees.
  - An absolute path, or a path starting with `~`, matches the directory and its subdirectories.
    It is compared to the project root of the session and the root of its repository. Symlinks are not resolved.

## Limitations
- The compaction runs only when the turn has ended, not in the middle of a turn right after the commit.
  For long turns, set also the auto-compact window, e.g. `/autocompact 500k`.
- If a new turn starts before the compaction, or the turn is interrupted or fails,
  the context use is checked again at the end of the next turn.
- The commits of subagents are ignored, and commits made with other tools (e.g. the Git tools of an MCP server)
  or Git aliases are not noticed.
- The mod runs in the Claude Code process of the session.
  For Remote Control sessions it must therefore be loaded on the computer that hosts the session.

## Implementation notes
The mod runs the command `/compact` with `$.command.run()` instead of calling `$.session.compact()`,
since the latter is refused in headless sessions (`claude -p` and the Agent SDK, which the Claude Desktop app also uses).
Tested with Claude Code 2.1.345 in a headless streaming session.

## Files
- `.claude-plugin/plugin.json`: the plugin manifest, including the settings
- `hooks/hooks.json`: lists the hooks module
- `hooks/register.ts`: the hooks module
- `hooks/commit.ts`: recognizes the commits from the commands and their output
- `hooks/project.ts`: recognizes the projects where the mod is active
- `hooks/register.test.ts`: the unit tests
- `tsconfig.json`: extends `.claude-plugin/types/tsconfig.json`, which Claude Code writes when it loads the mod

## Development
```bash
claude plugin validate claude/mods/compact-after-commit
claude plugin test claude/mods/compact-after-commit
tsc -p claude/mods/compact-after-commit
```
On a fresh clone, load the mod once in an interactive session (e.g. with `--plugin-dir`) before type-checking it.
Headless sessions do not write the type declarations.
