import type { EngineInterface, Register } from 'claude-code'

import { hasCommitted } from './commit'
import { matchesProject } from './project'

const DEFAULT_THRESHOLD_TOKENS = 300_000
// Let a prompt that was queued during the turn start first. The commit is then checked again after its turn.
const DELAY_MS = 1000
const INSTRUCTIONS =
  'The work so far has been committed to Git. Keep the hashes and contents of the commits, ' +
  'the remaining uncommitted changes, the key results (e.g. benchmarks and tests), the decisions and instructions ' +
  'of the user, the background work that is still running, and the next tasks. ' +
  'Leave out details that can be read from the repository.'

type State = {
  /** Whether there has been a commit since the last check of the context use */
  isCommitted: boolean
  /** The number of turns started, for noticing that a new turn began while waiting to compact */
  turns: number
}

/**
 * Compact the conversation once the session is idle, unless a new turn starts first.
 *
 * This runs the command `/compact` instead of `$.session.compact()`, which is not available in headless sessions,
 * such as those of the Claude Desktop app.
 */
async function compact($: EngineInterface, state: State, tokens: number): Promise<void> {
  const turn = state.turns
  await $.clock.sleep(DELAY_MS)
  if (state.turns !== turn || !state.isCommitted) return
  state.isCommitted = false
  $.ui.toast(`Compacting after a commit at ${Math.round(tokens / 1000)}k tokens`)
  try {
    await $.command.run({ command: 'compact', args: INSTRUCTIONS })
  } catch (e) {
    $.ui.toast(`Compacting after a commit failed: ${String(e)}`)
  }
}

/** Whether the mod is active in the project of this session. */
async function isActive($: EngineInterface, projects: readonly string[]): Promise<boolean> {
  if (projects.length === 0) return true
  const repo = await $.session.repo()
  const home = (await $.env.get('HOME')) ?? (await $.env.get('USERPROFILE'))
  // The root of the repository is that of the main working tree, so that its worktrees elsewhere match too.
  const directories = [await $.session.root(), ...(repo === null ? [] : [repo.root])]
  return projects.some(project => matchesProject(project, directories, repo?.remote ?? null, home))
}

export const register: Register = (on, options) => {
  const threshold =
    typeof options.thresholdTokens === 'number' ? options.thresholdTokens : DEFAULT_THRESHOLD_TOKENS
  const projects = Array.isArray(options.projects) ? options.projects.map(String) : []
  const state: State = { isCommitted: false, turns: 0 }

  on('tool.call', { tool: /^(Bash|PowerShell)$/ }, async ($, e, next) => {
    const ran = await next(e)
    // The commits of subagents are ignored, since they may be made in the middle of the main conversation's work.
    if (e.agentId === undefined && ran.deny === undefined && 'command' in e) {
      if (hasCommitted(String(e.command), ran.text ?? '', ran.isError === true)) state.isCommitted = true
    }
    return ran
  })

  on('turn.start', ($, e, next) => {
    if (e.agentId === undefined) state.turns += 1
    return next(e)
  })

  // Any other compaction, e.g. /compact, makes this one unnecessary.
  on('session.compact', async ($, e, next) => {
    const result = await next(e)
    if (e.agentId === undefined && e.trigger !== 'precompute' && result.skip === undefined) state.isCommitted = false
    return result
  })

  on('turn.complete', async ($, e, next) => {
    const result = await next(e)
    // After an interrupted or failed turn the work is probably unfinished, so wait for the next one.
    if (e.agentId !== undefined || e.reason !== 'answer' || !state.isCommitted) return result
    const { context } = await $.session.usage()
    if (context.tokens !== undefined && context.tokens >= threshold && (await isActive($, projects))) {
      // Not awaited, since the turn ends only after this hook has returned.
      void compact($, state, context.tokens)
    } else {
      state.isCommitted = false
    }
    return result
  })
}
