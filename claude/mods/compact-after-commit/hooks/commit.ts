// `git commit`, also with global options such as `git -C "some dir" commit`, but not e.g. `git commit-graph`
const COMMIT_COMMAND =
  /(?:^|[\s;&|(])git(?:\s+(?:-[cC]\s+(?:"[^"]*"|'[^']*'|\S+)|--?[\w-]+(?:=(?:"[^"]*"|'[^']*'|\S+))?))*\s+commit(?![\w-])/
// The summary line of a commit, e.g. "[main a3d00b0] Message" or "[main (root-commit) a3d00b0] Message"
const COMMIT_SUMMARY = /^\[[^\]\n]+ [0-9a-f]{7,64}\] /m
const NOTHING_COMMITTED = /nothing to commit|nothing added to commit|no changes added to commit/

/**
 * Whether a shell command made a Git commit.
 *
 * A failed command counts only if its output has the summary line of a commit,
 * since a later part of the command may be what failed, e.g. in `git commit -m "..." && git push`.
 */
export function hasCommitted(command: string, output: string, isError: boolean): boolean {
  if (!COMMIT_COMMAND.test(command)) return false
  if (COMMIT_SUMMARY.test(output)) return !command.includes('--dry-run')
  return !isError && !command.includes('--dry-run') && !NOTHING_COMMITTED.test(output)
}
