/**
 * The free lane has no local quota lock:
 *
 * 1. one real 429 fails that turn with the quota code — it does not open a
 *    local breaker;
 * 2. the next turn (same or different session) still reaches the upstream and
 *    reports whatever the upstream answers;
 * 3. a manual probe always sends its real request, even right after a 429;
 * 4. a client-gate 403 (FreeTierError) fails that turn, is recorded as unknown
 *    (never "unavailable"), and does not lock the lane;
 * 5. a legacy lane lock persisted by an older build is ignored and cleared;
 * 6. a real success records passive availability and keeps the lane open.
 *
 * Everything runs against a loopback fixture; no live traffic.
 * Run: node scripts/free-lane-quota-test.mjs
 */
import assert from 'node:assert/strict'
import http from 'node:http'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

process.env.OUR_FREE_MODEL_FREE_TRANSPORT = 'node'

let failures = 0
const check = (name, actual, expected) => {
  const ok = JSON.stringify(actual) === JSON.stringify(expected)
  if (!ok) failures++
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${ok ? '' : `\n       got      ${JSON.stringify(actual)}\n       expected ${JSON.stringify(expected)}`}`)
}

/** One fixture upstream with scripted POST responses and a request counter. */
function startFixture() {
  const turns = []
  const script = []
  const server = http.createServer((req, res) => {
    let raw = ''
    req.on('data', chunk => { raw += chunk })
    req.on('end', () => {
      const step = script.shift() ?? { status: 500 }
      turns.push({ path: req.url, headers: req.headers, body: JSON.parse(raw || '{}') })
      if (step.sse === true) {
        res.writeHead(200, { 'content-type': 'text/event-stream' })
        res.end(`data: ${JSON.stringify({ choices: [{ delta: { content: 'PONG' }, finish_reason: null }] })}\n\ndata: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: 'stop' }], usage: { prompt_tokens: 3, completion_tokens: 1, total_tokens: 4 } })}\n\ndata: [DONE]\n\n`)
        return
      }
      res.writeHead(step.status, { 'content-type': 'application/json', ...(step.headers ?? {}) })
      res.end(JSON.stringify(step.body ?? { error: { message: 'fixture' } }))
    })
  })
  return new Promise(resolve => {
    server.listen(0, '127.0.0.1', () => resolve({ server, turns, script, port: server.address().port }))
  })
}

const dataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'ofm-quota-'))
process.env.OUR_FREE_MODEL_BASE = '' // replaced after the fixture binds
process.env.OUR_FREE_MODEL_KILO_BASE = 'http://127.0.0.1:1'

const { server, turns, script, port } = await startFixture()
process.env.OUR_FREE_MODEL_BASE = `http://127.0.0.1:${port}`

const { createRuntimeStores, createModelRuntime } = await import('../src/core/runtime.js')
const { CODE } = await import('../src/http.js')
const { STATE } = await import('../src/probe.js')

const stores = createRuntimeStores({ dataDir, logger: { warn: () => {} } })
const runtime = createModelRuntime({
  ...stores,
  logger: { warn: () => {}, info: () => {} },
  onTopology: () => {},
})
const adapter = runtime.adapter
const entry = runtime.catalog.find(row => row.id === 'deepseek-v4.1-flash-free')
assert.ok(entry, 'the fallback roster carries the DeepSeek free model')

const turn = (sessionId = 'quota:probe') => {
  const chunks = []
  const stream = adapter.stream({
    model: entry.id,
    messages: [{ role: 'user', content: 'ping' }],
    sessionId,
  }, entry, runtime.state())
  return (async () => {
    try {
      for await (const chunk of stream) chunks.push(chunk)
    } catch (error) {
      return { ok: false, code: error?.code, failure: error, message: String(error?.message ?? error) }
    }
    const failed = chunks.find(chunk => chunk.type === 'finish' && chunk.reason?.kind === 'error')
    if (failed) {
      const failure = failed.reason.failure ?? {}
      return { ok: false, code: failure.code, failure, message: String(failure.message ?? '') }
    }
    return { ok: true, chunks }
  })()
}

console.log('=== 1. a real 429 fails that turn but opens no local breaker ===')
{
  script.push({ status: 429, headers: { 'retry-after': '120' }, body: { type: 'error', error: { type: 'FreeUsageLimitError', message: 'Free usage limit reached. Free models work in OpenCode (https://opencode.ai); subscribe to OpenCode Go to keep going: https://opencode.ai/go' } } })
  const first = await turn()
  check('the turn fails with the quota code', [first.ok, first.code], [false, CODE.quota])
  check('exactly one request reached the wall', turns.length, 1)
  const lane = stores.availability.get().lane
  check('no lane lock is written', [lane?.state ?? 'ok', lane?.retryAt], ['ok', undefined])
  check('the gate stays open', runtime.laneGate(), { ok: true })
  check('the refused model reads throttled', stores.availability.get().results[entry.id]?.state, 'throttled')
}

console.log('\n=== 2. the next turn still goes to the real upstream ===')
{
  const before = turns.length
  script.push({ status: 429, body: { type: 'error', error: { type: 'FreeUsageLimitError', message: 'Free usage limit reached.' } } })
  const second = await turn()
  check('the second turn is the upstream 429, not a local refusal', [second.ok, second.code, second.failure?.laneQuota], [false, CODE.quota, undefined])
  check('the wall received the second request', turns.length, before + 1)
  script.push({ sse: true })
  const third = await turn('quota:other-session')
  check('a different session is also sent and can succeed', [third.ok, turns.length], [true, before + 2])
}

console.log('\n=== 3. a manual probe always sends its real request ===')
{
  script.push({ status: 429, body: { type: 'error', error: { type: 'FreeUsageLimitError', message: 'Free usage limit reached.' } } })
  await turn()
  const before = turns.length
  script.push({ sse: true })
  const outcome = await runtime.refreshAvailability(true, { model: entry.id })
  check('the probe ran instead of being skipped', [outcome?.skipped, turns.length], [undefined, before + 1])
  check('the probe result was recorded', outcome?.[entry.id]?.state, STATE.available)
}

console.log('\n=== 4. a client-gate 403 fails that turn without locking the lane ===')
{
  script.push({ status: 403, body: { type: 'error', error: { type: 'FreeTierError', message: "OpenCode's free tier can only be used from within OpenCode" } } })
  const locked = await turn()
  check('the turn fails with the lane-lock code', [locked.ok, locked.code], [false, CODE.laneLocked])
  check('the lane state stays open', stores.availability.get().lane?.state ?? 'ok', 'ok')
  check('the passive row is unknown, not unavailable', stores.availability.get().results[entry.id]?.state, STATE.unknown)
  const before = turns.length
  script.push({ sse: true })
  const again = await turn()
  check('the next turn is sent to the wall and answers', [again.ok, turns.length], [true, before + 1])
}

console.log('\n=== 5. a legacy lane lock persisted by an older build is cleared on load ===')
{
  stores.availability.edit(value => ({
    ...value,
    lane: { state: 'quota', at: Date.now(), retryAt: Date.now() + 30 * 60_000, message: 'Free usage limit reached.' },
    manualResults: {
      ...value.manualResults,
      [entry.id]: { state: STATE.unknown, source: 'manual', at: Date.now(), detail: 'our free model is holding this lane shut locally: a quota 429 opened a cooldown' },
    },
    results: {
      ...value.results,
      [entry.id]: { state: STATE.throttled, source: 'passive', at: Date.now() },
    },
  }))
  stores.availability.flush()
  const reloaded = createModelRuntime({
    ...stores,
    logger: { warn: () => {}, info: () => {} },
    onTopology: () => {},
  })
  check('the stale lock is gone from disk', stores.availability.get().lane?.state, 'ok')
  check('old local-gate refusals are not replayed as test failures', stores.availability.get().manualResults?.[entry.id], undefined)
  check('the reloaded gate is open', reloaded.laneGate(), { ok: true })
  check('clearing again is a no-op', reloaded.clearLaneBreaker(), false)
  reloaded.dispose()
}

console.log('\n=== 6. a real success records passive availability ===')
{
  stores.availability.edit(value => ({ ...value, results: { ...value.results, [entry.id]: { state: STATE.throttled, source: 'passive', at: 1 } } }))
  script.push({ sse: true })
  const good = await turn()
  check('the turn answers', good.ok, true)
  const row = stores.availability.get().results[entry.id]
  check('the model reads available from live traffic', [row?.state, row?.source], ['available', 'passive'])
  check('the lane stays open', stores.availability.get().lane?.state ?? 'ok', 'ok')
}

server.close()
stores.dispose()
fs.rmSync(dataDir, { recursive: true, force: true })

console.log(failures === 0 ? '\nall free-lane quota checks passed' : `\n${failures} free-lane quota check(s) failed`)
process.exitCode = failures === 0 ? 0 : 1
