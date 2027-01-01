## zsh
The default shell of most sessions on this computer is zsh, not bash, also in the shell tool of an agent.
Check with `echo $SHELL $ZSH_VERSION`. The differences from bash that have caused errors:
- An unquoted `$var` is not split into words: with `args="-C 0 text"`, `cmd $args` passes one argument `-C 0 text`.
  Use an array (`args=(-C 0 "two words")`, `cmd "${args[@]}"`), or split explicitly with `cmd ${=args}`.
  Arrays are indexed from 1. The same applies to `set -- $v`, e.g. in `for v in "file.yaml 0,1"; do set -- $v; ...`:
  `$1` is then the whole string and `$2` is empty.
- With the default option `multios`, `cmd 2>&1 >file | tail -1` sends stdout both to the file and to the pipe,
  instead of only stderr to the pipe as in bash. Redirect the streams to separate files (`>out 2>err`) and read them
  afterwards, or run the line with `bash -c '...'`.
- An unmatched glob is an error ("no matches found") instead of being passed on as is, also in arguments such as
  `grep -r --include=*.py`, `find . -name *.cpp` and `git grep x -- *.cpp`. The shell skips that command but runs
  the rest of the script, and the exit code may still be 0, so `grep -r x --include=*.cpp . | head` looks like a
  search without results. The error comes from the shell, so `2>/dev/null` after the command does not hide it.
  Quote every pattern that is for the command, not the shell: `--include='*.py'`, `find . -name '*.cpp'`,
  `git grep -n x -- '*.cpp'`, `rsync --exclude='*.o'`. Use `setopt nullglob` before a loop over files that may
  not exist. Glob qualifiers such as `*(N)` may be disabled.
- `$var:t`, `$var:h`, `$var:r`, `$var:e` and the other history modifiers are applied also inside double quotes:
  with `i=new`, `docker build -t "hq-$i:test"` builds `hq-newest` instead of `hq-new:test`, without an error.
  Write `"${i}:test"` whenever a colon follows a variable, e.g. in image tags, `host:path` and `file:line`.
- For longer scripts written for bash, run them with `bash -c '...'` or put them in a file with a bash shebang.

### Stopping and finding processes
- Don't use `pkill -f PATTERN` or `pgrep -f PATTERN` with a plain pattern: the shell tool runs commands as
  `zsh -c '<script>'`, so the pattern also matches the shell itself. `pkill -f` then kills its own shell and the rest of
  the script doesn't run, and a `while pgrep -f ...` loop never ends. This happens in bash too.
  - Prefer PIDs: save `$!` when starting a background process (`cmd & echo $! > cmd.pid`), and use `kill "$(cat cmd.pid)"`
    and `kill -0 PID`. For background tasks of the agent harness, use its own stop tool.
  - If you need a pattern, put one character in brackets, and limit it to your own processes:
    `pkill -u "$USER" -f '[m]y_script.py'`. The plain name must not appear elsewhere in the same command.
  - Check the matches with `pgrep -u "$USER" -af '[m]y_script.py'` before killing.

### Core utilities
- The core utilities are from uutils (Rust) instead of GNU, and some old option forms don't work. This applies in bash too.
  `tail -1 file1 file2` fails with "unexpected argument '-1' found", although `tail -1 file` works.
  Use `tail -n 1 file1 file2`.
