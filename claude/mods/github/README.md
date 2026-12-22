# github

A Claude Code plugin for the [GitHub MCP server](https://github.com/github/github-mcp-server).
It replaces the plugin `github@claude-plugins-official`, which needs a token in the environment variable
`GITHUB_PERSONAL_ACCESS_TOKEN`.
This plugin uses the token of the GitHub CLI instead: Claude Code runs
[`agx_ai/claude/github.py`](../../../agx_ai/claude/github.py) as the `headersHelper` each time it connects.

## Usage
1. Install the GitHub CLI and log in with `gh auth login`.
2. Ensure that `python3` is on the `PATH`.
3. Remove `github@claude-plugins-official` from the `enabledPlugins` of the projects.

The plugin is loaded in every session by `CLAUDE_CODE_PLUGIN_DIRS` in [`claude/settings.json`](../../settings.json).
See [`claude/AGENTS.md`](../../AGENTS.md) for how the paths work on both Linux and Windows.

Check the connection with `claude mcp list`.

The MCP server has the permissions of the token of the GitHub CLI, which usually include writing to the repositories.
