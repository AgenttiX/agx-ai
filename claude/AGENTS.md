# AGENTS.md

`settings.json` in this directory is linked to `~/.claude/settings.json` on both Linux and Windows
(see `../agx_ai/claude/setup.py`), so it has to work on both.
It cannot have comments, so the notes on it are here.

## CLAUDE_CODE_PLUGIN_DIRS
This variable in the `env` block loads the plugins of `./mods/` in every session.
Claude Code separates its paths with `:` on Linux and with `;` on Windows, and skips relative and missing paths.
The value therefore has a part for each OS:
```
~/Git/A:~/git/A:~/Git/B:~/git/B:;~/Git/A;~/Git/B
```
- Linux splits this at `:`. The repository may be in `~/Git` or `~/git`, so each plugin has both paths,
  and the missing one is skipped.
  The last item is the whole part for Windows. It starts with `;`, so it is skipped as a relative path.
- Windows splits this at `;`. The first item is the whole part for Linux, which is skipped as a missing path.
  This causes a harmless warning of a missing path in the debug log.
  One path per plugin is sufficient, since the paths are case-insensitive.

When adding or removing a plugin, change both parts, and keep the `:;` between them.
Check the result with `claude --debug-file FILE mcp list`: the file should have the line
`Loaded inline plugin from path: NAME` for each plugin.
