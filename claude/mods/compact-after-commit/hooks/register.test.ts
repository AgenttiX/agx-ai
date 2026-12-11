import { describe, expect, mock, test } from 'claude-code/testing'
import type { On } from 'claude-code'

import { hasCommitted } from './commit'

const SUMMARY = '[main a3d00b0] Message\n 1 file changed, 1 insertion(+)'

describe('hasCommitted', () => {
  test('recognizes commits', () => {
    for (const command of [
      'git commit -m "Message"',
      'cd repo && git add -A && git commit -F message.txt',
      'git -C "some dir" -c user.name=x --no-pager commit -m x',
      'git add a\ngit commit -m x',
      '(git commit -m x)',
    ]) {
      expect(hasCommitted(command, SUMMARY, false), command).toBe(true)
      // Quiet commits have no output.
      expect(hasCommitted(command, '', false), command).toBe(true)
    }
    expect(hasCommitted('git commit -m x', '[main (root-commit) a3d00b0] x', false)).toBe(true)
  })

  test('ignores other commands', () => {
    for (const command of [
      'git status',
      'git log --grep commit',
      'git commit-graph write',
      'git show commit',
      'git commit --dry-run',
      'legit commit',
    ]) {
      expect(hasCommitted(command, SUMMARY, false), command).toBe(false)
    }
  })

  test('ignores failed commits, but not a failure after the commit', () => {
    expect(hasCommitted('git commit -m x', 'Exit code 1\nlint failed', true)).toBe(false)
    expect(hasCommitted('git commit -m x | tail', 'nothing to commit, working tree clean', false)).toBe(false)
    expect(hasCommitted('git commit -m x && git push', `Exit code 1\n${SUMMARY}\nrejected`, true)).toBe(true)
  })
})

/** Stand for the engine: a session with the given context use. */
function engine(on: On, tokens: number) {
  const clock = mock.clock(on)
  const compactions: string[] = []
  on('tool.call', () => ({ result: {}, text: SUMMARY }))
  on('turn.start', (_, e) => ({ turnId: e.turnId }))
  on('turn.complete', (_, e) => ({ text: e.answer }))
  on('session.usage', () => ({
    value: { startedAt: 0, context: { tokens, window: 1_000_000 }, rateLimits: [], cost: { usd: 0 } },
  }))
  on('command.run', { command: 'compact' }, (_, e) => {
    compactions.push(e.args)
    return { text: 'Compacted' }
  })
  on('session.compact', () => ({ messages: [{ role: 'user', text: 'Summary', toolUses: [] }] }))
  on('ui.toast', () => ({ value: undefined }))
  return { clock, compactions }
}

const COMMIT = { tool: 'Bash', command: 'git commit -m x' } as const
const END = { answer: 'Done', durationMs: 1000, isAborted: false, reason: 'answer' } as const

describe('compaction', () => {
  test('compacts once after a commit above the default threshold', async ($, on) => {
    const { clock, compactions } = engine(on, 300_000)
    await $.turn.start({ text: '', turnId: 't1' })
    await $.tool.call(COMMIT)
    await $.turn.complete({ ...END, turnId: 't1' })
    expect(compactions.length).toBe(0)
    await clock.advance(60_000)
    expect(compactions.length).toBe(1)
    expect(compactions[0]).toContain('committed to Git')

    await $.turn.start({ text: '', turnId: 't2' })
    await $.turn.complete({ ...END, turnId: 't2' })
    await clock.advance(60_000)
    expect(compactions.length).toBe(1)
  })

  test('does nothing below the threshold', async ($, on) => {
    const { clock, compactions } = engine(on, 299_999)
    await $.tool.call(COMMIT)
    await $.turn.complete({ ...END, turnId: 't1' })
    await clock.advance(60_000)
    expect(compactions.length).toBe(0)
  })

  test('does nothing without a commit', async ($, on) => {
    const { clock, compactions } = engine(on, 900_000)
    await $.tool.call({ tool: 'Bash', command: 'git status' })
    await $.turn.complete({ ...END, turnId: 't1' })
    await clock.advance(60_000)
    expect(compactions.length).toBe(0)
  })

  test('uses the configured threshold', { options: { thresholdTokens: 50_000 } }, async ($, on) => {
    const { clock, compactions } = engine(on, 50_000)
    await $.tool.call(COMMIT)
    await $.turn.complete({ ...END, turnId: 't1' })
    await clock.advance(60_000)
    expect(compactions.length).toBe(1)
  })

  test('does nothing if the conversation was already compacted after the commit', async ($, on) => {
    const { clock, compactions } = engine(on, 400_000)
    await $.tool.call(COMMIT)
    await $.session.compact({ trigger: 'auto', messages: [{ role: 'user', text: 'Hello', toolUses: [] }] })
    await $.turn.complete({ ...END, turnId: 't1' })
    await clock.advance(60_000)
    expect(compactions.length).toBe(0)
  })

  test('waits for the end of a new turn that starts first', async ($, on) => {
    const { clock, compactions } = engine(on, 400_000)
    await $.turn.start({ text: '', turnId: 't1' })
    await $.tool.call(COMMIT)
    await $.turn.complete({ ...END, turnId: 't1' })
    await $.turn.start({ text: 'Next', turnId: 't2' })
    await clock.advance(60_000)
    expect(compactions.length).toBe(0)
    await $.turn.complete({ ...END, turnId: 't2' })
    await clock.advance(60_000)
    expect(compactions.length).toBe(1)
  })

  test('waits for the next turn after an interrupted one', async ($, on) => {
    const { clock, compactions } = engine(on, 400_000)
    await $.tool.call(COMMIT)
    await $.turn.complete({ ...END, isAborted: true, reason: 'aborted', turnId: 't1' })
    await clock.advance(60_000)
    expect(compactions.length).toBe(0)
    await $.turn.complete({ ...END, turnId: 't2' })
    await clock.advance(60_000)
    expect(compactions.length).toBe(1)
  })

  test('ignores the commits and turns of subagents', async ($, on) => {
    const { clock, compactions } = engine(on, 400_000)
    await $.tool.call({ ...COMMIT, agentId: 'a1' })
    await $.turn.complete({ ...END, turnId: 't1' })
    await $.tool.call(COMMIT)
    await $.turn.complete({ ...END, turnId: 't2', agentId: 'a1' })
    await clock.advance(60_000)
    expect(compactions.length).toBe(0)
  })
})
