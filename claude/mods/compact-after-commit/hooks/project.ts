/** Normalize a path for comparison: forward slashes, no trailing slash, and lower case on Windows. */
function normalize(path: string): string {
  const normalized = path.replace(/\\/g, '/').replace(/\/+$/, '')
  return /^[a-z]:/i.test(normalized) ? normalized.toLowerCase() : normalized
}

/**
 * Whether a project of the settings is the project of the session.
 *
 * @param project `owner/name` of a repository, or an absolute path or a path starting with `~`
 * @param directories the directories of the session, i.e. the project root and the root of its repository
 * @param remote the URL of the origin remote of the session's repository
 * @param home the home directory
 */
export function matchesProject(
  project: string,
  directories: readonly string[],
  remote: string | null,
  home: string | undefined,
): boolean {
  if (/^([/\\~]|[a-z]:)/i.test(project)) {
    const path = normalize(home === undefined ? project : project.replace(/^~(?=$|[/\\])/, () => home))
    return directories.some(directory => `${normalize(directory)}/`.startsWith(`${path}/`))
  }
  const name = remote?.match(/[:/]([^/:]+\/[^/]+?)(?:\.git)?\/*$/)?.[1]
  return name !== undefined && name.toLowerCase() === project.toLowerCase()
}
