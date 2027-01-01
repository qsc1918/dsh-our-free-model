/**
 * Headroom: context compression through an external service.
 *
 * The fourth saver in the set this plugin ports from the upstream router, and
 * the only one that is not local code. RTK rewrites tool output with rules that
 * run in-process; Headroom is a separate service (`headroom`, default
 * `http://localhost:8787`) whose `/v1/compress` endpoint re-encodes a whole
 * transcript — including the parts no rule table can safely touch, and with the
 * optional `code`/`ml` extras, AST- and model-based passes.
 *
 * Because the service is external, everything here is built around one rule:
 * **fail open**. A proxy that is down, slow, malformed or lying must never turn
 * into a failed turn — the request simply goes out uncompressed, with the reason
 * recorded where the savings panel can show it. The one exception worth its own
 * name is *phantom savings*: the service reports a large token delta while the
 * body barely shrank, which is not a failure but it is not a saving either, and
 * reporting it as one would make the panel flatter the proxy.
 *
 * The wire adaptation is the part this port owns. `/v1/compress` takes OpenAI
 * chat messages, and this plugin builds three shapes:
 *
 * - `chat` — the transcript is sent as-is, including tool calls and tool
 *   results. Only a message's own string `content` may be rewritten; every
 *   structural field (`tool_calls`, `tool_call_id`, `name`, ...) must come back
 *   identical or the whole pass is abandoned.
 * - `responses` — every input item gets a slot in an OpenAI-chat projection so
 *   the whole transcript reaches the proxy: tool calls become assistant
 *   `tool_calls`, tool outputs become `tool` messages, reasoning/multimodal
 *   items become read-only placeholders. Only plain text owned by a message or
 *   a string tool output is written back; count and order are verified first.
 * - `messages` — Anthropic blocks are never rebuilt. Each message's *text* is
 *   projected, compressed, and written back into the same slot; messages whose
 *   content is not pure text (tool results, images, tool_use) are sent as empty
 *   placeholders to hold their position and are left untouched on the way back.
 *   The proxy therefore cannot damage structure it was never shown.
 *
 * Every write-back path checks the returned count and roles first and aborts
 * the whole compression on any mismatch — a proxy that returns fewer messages
 * than it was sent is a proxy that is about to corrupt a transcript.
 *
 * @module src/token-saver/headroom.js
 */

import { discardResponseBody } from '../response-body.js'

const DEFAULT_TIMEOUT_MS = 3000
/** Below this share of shrink, a reported token delta is treated as phantom. */
const MIN_SHRINK_RATIO = 0.05
const MAX_PROXY_RESPONSE_BYTES = 8 * 1024 * 1024
/** Responses text-part types the compressor may see and rewrite in place. */
const PURE_RESPONSES_PART_TYPES = new Set(['input_text', 'output_text', 'text'])

export const HEADROOM_DEFAULT_TIMEOUT_MS = DEFAULT_TIMEOUT_MS

function normalizeTimeout(value) {
  return typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : DEFAULT_TIMEOUT_MS
}

function jsonBytes(value) {
  try {
    return new TextEncoder().encode(JSON.stringify(value) || '').length
  } catch {
    return 0
  }
}

function setDiagnostic(diagnostics, reason) {
  if (diagnostics && !diagnostics.reason) diagnostics.reason = reason
}

/** The URL is user input, so its credentials and query never reach a log line. */
function maskEndpoint(endpoint) {
  try {
    const parsed = new URL(endpoint)
    parsed.username = ''
    parsed.password = ''
    parsed.search = ''
    parsed.hash = ''
    return parsed.toString()
  } catch {
    return String(endpoint).replace(/\/\/[^/@\s]+@/, '//').replace(/[?#].*$/, '')
  }
}

function describeFetchError(error) {
  const cause = error?.cause
  const code = cause?.code || error?.code
  const message = String(cause?.message || error?.message || error)
  const safe = message.replace(/https?:\/\/[^\s"'<>]+/gi, '[endpoint]')
  return code ? `${code}: ${safe}` : safe
}

/** `http://host:8787` -> `http://host:8787/v1/compress`, preserving any query. */
export function buildCompressEndpoint(url) {
  const raw = String(url ?? '').trim()
  if (raw === '') return ''
  try {
    const parsed = new URL(raw)
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return ''
    if (parsed.username || parsed.password) return ''
    parsed.pathname = `${parsed.pathname.replace(/\/$/, '')}/v1/compress`
    parsed.hash = ''
    return parsed.toString()
  } catch {
    return ''
  }
}

/** How big the request is, and where the bytes sit — the panel's before/after. */
function captureSizeSnapshot(body) {
  const messages = Array.isArray(body?.messages) ? body.messages : Array.isArray(body?.input) ? body.input : []
  const toolHistory = (messages ?? []).filter(message => message?.role === 'tool'
    || message?.role === 'function'
    || Array.isArray(message?.tool_calls) && message.tool_calls.length > 0
    || Array.isArray(message?.content) && message.content.some?.(part => part?.type === 'tool_use' || part?.type === 'tool_result' || part?.type === 'function_call' || part?.type === 'function_call_output')) ?? []
  return {
    bodyBytes: jsonBytes(body),
    messageBytes: (messages ?? []).length > 0 ? jsonBytes(messages) : 0,
    toolSchemaBytes: jsonBytes(body?.tools || []),
    toolHistoryBytes: jsonBytes(toolHistory),
  }
}

// ── the OpenAI call ──────────────────────────────────────────────────────────

async function callCompress(url, messages, model, timeoutMs, compressUserMessages, diagnostics, signal) {
  const endpoint = buildCompressEndpoint(url)
  diagnostics.endpoint = maskEndpoint(endpoint)
  const payload = { messages, model }
  if (compressUserMessages) payload.config = { compress_user_messages: true }
  let response
  try {
    response = await fetch(endpoint, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(payload),
      redirect: 'error',
      // The caller's abort rides along, but the timeout is this feature's own:
      // a slow compressor must cost the turn its budget, not the whole window.
      signal: signal ? AbortSignal.any([signal, AbortSignal.timeout(timeoutMs)]) : AbortSignal.timeout(timeoutMs),
    })
  } catch (error) {
    setDiagnostic(diagnostics, `request failed: ${describeFetchError(error)}`)
    return null
  }
  if (!response.ok) {
    discardResponseBody(response)
    setDiagnostic(diagnostics, `proxy returned HTTP ${response.status}`)
    return null
  }
  let data
  try {
    data = await readJsonBounded(response)
  } catch (error) {
    setDiagnostic(diagnostics, error instanceof SyntaxError
      ? `proxy response was not JSON (${error?.message ?? error})`
      : `proxy response rejected (${error?.message ?? error})`)
    return null
  }
  if (!Array.isArray(data?.messages)) {
    setDiagnostic(diagnostics, 'proxy response missing messages[]')
    return null
  }
  // Normalise both the real service's flat counters and the older nested shape
  // so callers always read `data.stats.tokens_saved`.
  data.stats = headroomStats(data)
  return data
}

async function readJsonBounded(response, maxBytes = MAX_PROXY_RESPONSE_BYTES) {
  const declared = Number(response.headers.get('content-length'))
  if (Number.isFinite(declared) && declared > maxBytes) {
    discardResponseBody(response)
    throw new Error('response exceeds the size limit')
  }
  if (!response.body) {
    const text = await response.text()
    if (Buffer.byteLength(text, 'utf8') > maxBytes) throw new Error('response exceeds the size limit')
    return JSON.parse(text)
  }
  const reader = response.body.getReader()
  const chunks = []
  let total = 0
  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      if (!value) continue
      total += value.byteLength
      if (total > maxBytes) {
        await reader.cancel().catch(() => {})
        throw new Error('response exceeds the size limit')
      }
      chunks.push(value)
    }
  } finally {
    try { reader.releaseLock() } catch { /* already released after cancel */ }
  }
  return JSON.parse(Buffer.concat(chunks.map(chunk => Buffer.from(chunk))).toString('utf8'))
}

// ── wire projections ─────────────────────────────────────────────────────────

function sameJson(a, b) {
  if (a === b) return true
  if (a === null || b === null || typeof a !== 'object' || typeof b !== 'object') return false
  if (Array.isArray(a) !== Array.isArray(b)) return false
  if (Array.isArray(a)) return a.length === b.length && a.every((row, index) => sameJson(row, b[index]))
  const keys = Object.keys(a)
  if (keys.length !== Object.keys(b).length) return false
  return keys.every(key => Object.hasOwn(b, key) && sameJson(a[key], b[key]))
}

function cloneJson(value) {
  try { return structuredClone(value) } catch { return JSON.parse(JSON.stringify(value)) }
}

/** The service answers with flat token counters; older contracts nest them under `stats`. */
function headroomStats(data) {
  const nested = data?.stats !== null && typeof data?.stats === 'object' ? data.stats : null
  const read = key => {
    const value = nested?.[key] ?? data?.[key]
    const number = Number(value)
    return Number.isFinite(number) ? number : 0
  }
  return {
    ...(nested ?? {}),
    tokens_before: read('tokens_before'),
    tokens_after: read('tokens_after'),
    tokens_saved: read('tokens_saved'),
    compression_ratio: Number(nested?.compression_ratio ?? data?.compression_ratio) || 0,
    transforms_applied: Array.isArray(data?.transforms_applied) ? data.transforms_applied : (Array.isArray(nested?.transforms_applied) ? nested.transforms_applied : []),
  }
}

function textOfOpenAiContent(content) {
  if (typeof content === 'string') return content
  if (!Array.isArray(content)) return null
  const parts = []
  for (const part of content) {
    if (typeof part === 'string') parts.push(part)
    else if (typeof part?.text === 'string') parts.push(part.text)
  }
  return parts.length > 0 ? parts.join('\n') : null
}

/**
 * Project an Anthropic `messages` payload into OpenAI messages without ever
 * rebuilding it.
 *
 * Each entry carries the projected `{role, content}` the proxy sees and a
 * `writable` flag: a message whose content is entirely text blocks can take the
 * compressed text back, while anything carrying a tool result, an image or a
 * tool call is sent only to hold its place in the count and is never written.
 */
function projectClaudeMessages(body) {
  const slots = []
  const messages = []
  if (typeof body.system === 'string' && body.system !== '') {
    messages.push({ role: 'system', content: body.system })
    slots.push({ kind: 'system' })
  }
  for (const message of Array.isArray(body.messages) ? body.messages : []) {
    const blocks = Array.isArray(message?.content) ? message.content : []
    const pureText = blocks.length > 0 && blocks.every(part => part?.type === 'text' && typeof part?.text === 'string')
    const text = pureText ? blocks.map(part => part.text).join('\n') : ''
    messages.push({ role: message?.role === 'assistant' ? 'assistant' : 'user', content: text })
    slots.push({ kind: pureText ? 'message' : 'readonly', blocks })
  }
  return { messages, slots }
}

/** Write the compressed text back into the Anthropic payload, in place. */
function applyClaudeMessages(body, projection, compressed, diagnostics) {
  const { messages: sent, slots } = projection
  if (compressed.length !== slots.length) {
    setDiagnostic(diagnostics, 'proxy response did not match the message count')
    return false
  }
  const updates = []
  for (let index = 0; index < slots.length; index += 1) {
    const returned = compressed[index]
    // Validate the whole answer before mutating any slot: a bad later message
    // must leave the original payload byte-identical, not half-compressed.
    if (!returned || typeof returned !== 'object' || Array.isArray(returned) || returned.role !== sent[index].role) {
      setDiagnostic(diagnostics, 'proxy response did not preserve message order')
      return false
    }
    const slot = slots[index]
    if (slot.kind === 'system') {
      if (typeof returned.content !== 'string' || returned.content === '') {
        setDiagnostic(diagnostics, 'proxy response dropped the system prompt text')
        return false
      }
      updates.push({ kind: 'system', text: returned.content })
      continue
    }
    if (slot.kind !== 'message') continue
    const text = textOfOpenAiContent(returned.content)
    // `null` is no text at all; an empty string is the proxy handing back a
    // message it emptied. Both abandon the pass — the payload is worth more
    // uncompressed than half-erased.
    if (text === null || text === '') {
      setDiagnostic(diagnostics, 'proxy response missing text content for a message')
      return false
    }
    updates.push({ kind: 'message', slot, text })
  }
  for (const update of updates) {
    if (update.kind === 'system') {
      body.system = update.text
      continue
    }
    // One text block per message, exactly as it was read out — the block array
    // itself is never rebuilt, so any structural property the payload had
    // (ordering, adjacent block types) survives untouched.
    update.slot.blocks.length = 0
    update.slot.blocks.push({ type: 'text', text: update.text })
  }
  return true
}

/**
 * Project a Responses `input` array onto the OpenAI chat shape the compressor
 * speaks, without ever rebuilding the items themselves.
 *
 * Every item gets one slot in the projection so the count and order can be
 * verified on the way back. Only plain text that lives in an item's own
 * top-level field is writable: a message's string content (or its single text
 * part), and a function/custom tool call output's string. Calls, reasoning and
 * structured/multimodal items travel as read-only placeholders and are never
 * written back — the proxy sees the whole transcript, and the caller's payload
 * keeps every byte of the parts this module does not own.
 */
function projectResponsesInput(body) {
  const slots = []
  const messages = []
  for (const item of body.input) {
    if (item === null || typeof item !== 'object' || Array.isArray(item)) {
      messages.push({ role: 'user', content: '' })
      slots.push({ kind: 'readonly', role: 'user' })
      continue
    }
    const type = typeof item.type === 'string' ? item.type : 'message'
    if (type === 'message') {
      const role = item.role === 'assistant' ? 'assistant' : ['system', 'developer'].includes(item.role) ? 'system' : 'user'
      const content = item.content
      if (typeof content === 'string') {
        messages.push({ role, content })
        slots.push({ kind: 'content', role, item })
      } else if (Array.isArray(content) && content.length === 1 && content[0] !== null && typeof content[0] === 'object'
        && PURE_RESPONSES_PART_TYPES.has(content[0].type) && typeof content[0].text === 'string') {
        messages.push({ role, content: content[0].text })
        slots.push({ kind: 'part', role, part: content[0] })
      } else {
        messages.push({ role, content: textOfOpenAiContent(content) ?? '' })
        slots.push({ kind: 'readonly', role })
      }
      continue
    }
    if (type === 'function_call' || type === 'custom_tool_call') {
      const args = type === 'function_call'
        ? (typeof item.arguments === 'string' ? item.arguments : JSON.stringify(item.arguments ?? ''))
        : (typeof item.input === 'string' ? item.input : JSON.stringify(item.input ?? ''))
      messages.push({ role: 'assistant', content: null, tool_calls: [{
        id: String(item.call_id ?? item.id ?? 'call'), type: 'function',
        function: { name: String(item.name ?? 'function'), arguments: args },
      }] })
      slots.push({ kind: 'readonly', role: 'assistant' })
      continue
    }
    if (type === 'function_call_output' || type === 'custom_tool_call_output') {
      const field = 'output'
      const output = item[field]
      const text = typeof output === 'string' ? output : textOfOpenAiContent(output) ?? JSON.stringify(output ?? '')
      messages.push({ role: 'tool', tool_call_id: String(item.call_id ?? ''), content: text })
      slots.push(typeof output === 'string' ? { kind: 'output', role: 'tool', item, field } : { kind: 'readonly', role: 'tool' })
      continue
    }
    if (type === 'reasoning') {
      messages.push({ role: 'assistant', content: '' })
      slots.push({ kind: 'readonly', role: 'assistant' })
      continue
    }
    messages.push({ role: 'user', content: typeof item.content === 'string' ? item.content : textOfOpenAiContent(item.content) ?? '' })
    slots.push({ kind: 'readonly', role: 'user' })
  }
  return { messages, slots }
}

function applyResponsesInput(slots, compressed, diagnostics) {
  if (!Array.isArray(compressed) || compressed.length !== slots.length) {
    setDiagnostic(diagnostics, 'proxy response did not match the input count')
    return false
  }
  const updates = []
  for (let index = 0; index < slots.length; index += 1) {
    const returned = compressed[index]
    const slot = slots[index]
    if (!returned || typeof returned !== 'object' || Array.isArray(returned) || returned.role !== slot.role) {
      setDiagnostic(diagnostics, 'proxy response did not preserve input order')
      return false
    }
    if (slot.kind === 'readonly') continue
    const text = typeof returned.content === 'string' ? returned.content : null
    if (text === null) {
      setDiagnostic(diagnostics, 'proxy response missing text content for an input item')
      return false
    }
    const original = slot.kind === 'part' ? slot.part.text : slot.item[slot.field ?? 'content']
    if ((original.length > 0 && text.length === 0) || (original.length === 0 && text.length > 0)) {
      setDiagnostic(diagnostics, 'proxy response emptied or invented input content')
      return false
    }
    if (slot.kind === 'content') updates.push({ item: slot.item, content: text })
    else if (slot.kind === 'part') updates.push({ part: slot.part, text })
    else updates.push({ item: slot.item, field: slot.field, text })
  }
  for (const update of updates) {
    if (update.part) update.part.text = update.text
    else if (update.field) update.item[update.field] = update.text
    else update.item.content = update.content
  }
  return true
}

/**
 * Chat can only be rewritten one-to-one. A message carrying tools, multimodal
 * parts or extra protocol fields is not sent at all: the compressor is
 * fail-open, so skipping the pass is safer than rebuilding a structure it was
 * never shown.
 */
function projectChatMessages(body, diagnostics) {
  const messages = []
  for (const message of body.messages) {
    if (!message || typeof message !== 'object' || Array.isArray(message) || typeof message.role !== 'string') {
      setDiagnostic(diagnostics, 'skipped: chat payload carries a non-message entry')
      return null
    }
    messages.push(cloneJson(message))
  }
  return messages
}

function applyChatMessages(body, sent, compressed, diagnostics) {
  if (!Array.isArray(compressed) || compressed.length !== sent.length) {
    setDiagnostic(diagnostics, 'proxy response did not match the message count')
    return false
  }
  const next = []
  for (let index = 0; index < sent.length; index += 1) {
    const original = sent[index]
    const returned = compressed[index]
    if (!returned || typeof returned !== 'object' || Array.isArray(returned) || returned.role !== original.role) {
      setDiagnostic(diagnostics, 'proxy response did not preserve message order')
      return false
    }
    if (Object.keys(returned).some(key => !Object.hasOwn(original, key))) {
      setDiagnostic(diagnostics, 'proxy response added unsupported message fields')
      return false
    }
    for (const key of Object.keys(original)) {
      if (key === 'content') continue
      if (!sameJson(returned[key], original[key])) {
        setDiagnostic(diagnostics, 'proxy response altered structural message fields')
        return false
      }
    }
    const updated = { ...original }
    if (typeof original.content === 'string') {
      if (typeof returned.content !== 'string') {
        setDiagnostic(diagnostics, 'proxy response missing text content for a message')
        return false
      }
      if ((original.content.length > 0 && returned.content.length === 0)
        || (original.content.length === 0 && returned.content.length > 0)) {
        setDiagnostic(diagnostics, 'proxy response emptied or invented message content')
        return false
      }
      updated.content = returned.content
    }
    next.push(updated)
  }
  body.messages = next
  return true
}

// ── the entry point ──────────────────────────────────────────────────────────

/**
 * Compress one request body through the proxy. Mutates `payload` in place and
 * returns the service's own stats, or `null` when nothing was compressed —
 * which is the normal outcome of a proxy that is off, missing or misbehaving.
 *
 * @param {object} payload - the outbound request body, already built and already
 *   through the RTK pass (the upstream order: rules first, then this)
 * @param {object} options - `{ wire, enabled, url, model, compressUserMessages, timeoutMs, signal, diagnostics }`
 * @returns {object|null} the proxy's `{messages, stats}` answer, or null
 */
export async function compressWithHeadroom(payload, options = {}) {
  const { wire, enabled, url, model, compressUserMessages, timeoutMs, signal } = options
  const diagnostics = options.diagnostics && typeof options.diagnostics === 'object' ? options.diagnostics : {}
  const budget = normalizeTimeout(timeoutMs)
  if (enabled !== true) {
    setDiagnostic(diagnostics, 'disabled')
    return null
  }
  if (typeof url !== 'string' || url.trim() === '') {
    setDiagnostic(diagnostics, 'missing proxy URL')
    return null
  }
  if (buildCompressEndpoint(url) === '') {
    setDiagnostic(diagnostics, 'invalid proxy URL')
    return null
  }
  if (payload === null || typeof payload !== 'object') {
    setDiagnostic(diagnostics, 'missing request body')
    return null
  }

  try {
    diagnostics.before = captureSizeSnapshot(payload)

    if (wire === 'chat' || wire === undefined) {
      if (!Array.isArray(payload.messages) || payload.messages.length === 0) {
        setDiagnostic(diagnostics, 'the chat payload carries no messages')
        return null
      }
      const projection = projectChatMessages(payload, diagnostics)
      if (projection === null) return null
      const data = await callCompress(url, projection, model, budget, compressUserMessages, diagnostics, signal)
      if (data === null) return null
      if (applyChatMessages(payload, projection, data.messages, diagnostics) !== true) return null
      diagnostics.after = captureSizeSnapshot(payload)
      return data
    }

    if (wire === 'responses') {
      // Tool calls, outputs, reasoning and structured messages all travel: the
      // proxy rewrites only the plain text it can compress, while calls and
      // structure stay read-only and are verified untouched on the way back.
      if (!Array.isArray(payload.input) || payload.input.length === 0) {
        setDiagnostic(diagnostics, 'the responses payload carries no input')
        return null
      }
      const projection = projectResponsesInput(payload)
      const data = await callCompress(url, projection.messages, model, budget, compressUserMessages, diagnostics, signal)
      if (data === null) return null
      if (applyResponsesInput(projection.slots, data.messages, diagnostics) !== true) return null
      diagnostics.after = captureSizeSnapshot(payload)
      return data
    }

    if (wire === 'messages') {
      const projection = projectClaudeMessages(payload)
      if (projection.messages.length === 0) {
        setDiagnostic(diagnostics, 'the messages payload carries nothing projectable')
        return null
      }
      const data = await callCompress(url, projection.messages, model, budget, compressUserMessages, diagnostics, signal)
      if (data === null) return null
      if (applyClaudeMessages(payload, projection, data.messages, diagnostics) !== true) return null
      diagnostics.after = captureSizeSnapshot(payload)
      return data
    }

    setDiagnostic(diagnostics, `unsupported wire "${wire ?? 'unknown'}"`)
    return null
  } catch (error) {
    setDiagnostic(diagnostics, `unexpected error: ${error?.message ?? String(error)}`)
    return null
  }
}

// ── reporting ────────────────────────────────────────────────────────────────

/** The service's own token accounting, as one log line. */
export function formatHeadroomLog(stats) {
  if (!stats) return null
  const counts = headroomStats(stats)
  const before = counts.tokens_before || 0
  const delta = counts.tokens_saved || 0
  const after = counts.tokens_after || 0
  const percent = before > 0 ? ((delta / before) * 100).toFixed(1) : '0'
  return `reported token delta=${delta} before=${before}${after ? ` after=${after}` : ''} (${percent}%)`.trim()
}

/** Where the bytes actually were, before and after. */
export function formatHeadroomSizeLog(diagnostics) {
  const before = diagnostics?.before
  const after = diagnostics?.after
  if (!before || !after) return ''
  const effective = before.bodyBytes > 0
    ? (((before.bodyBytes - after.bodyBytes) / before.bodyBytes) * 100).toFixed(1)
    : '0.0'
  return `body=${before.bodyBytes}B→${after.bodyBytes}B messages=${before.messageBytes}B→${after.messageBytes}B tools=${before.toolSchemaBytes || 0}B→${after.toolSchemaBytes || 0}B toolHistory=${before.toolHistoryBytes || 0}B→${after.toolHistoryBytes || 0}B effective=${effective}%`
}

/**
 * The service reports a saving the body does not show.
 *
 * A real compression shrinks the payload. When the reported token delta is
 * large but the bytes barely moved, the number is not a saving — it is the
 * proxy's own estimate of what *it* would have sent, and repeating it in the
 * panel would claim a saving this machine never made.
 */
export function isHeadroomPhantomSavings(stats, diagnostics, minShrinkRatio = MIN_SHRINK_RATIO) {
  if (!stats) return false
  const saved = headroomStats(stats).tokens_saved
  if (!saved || saved <= 0) return false
  const before = diagnostics?.before?.bodyBytes || 0
  const after = diagnostics?.after?.bodyBytes || 0
  if (before <= 0 || after <= 0) return false
  return after >= before * (1 - minShrinkRatio)
}

/**
 * Is there a live proxy at this URL? One cheap POST with a one-message body —
 * the smallest request the contract accepts, so the answer is about the
 * service, not about this payload. Never throws.
 */
export async function probeHeadroom(url, { timeoutMs = DEFAULT_TIMEOUT_MS, signal } = {}) {
  const endpoint = buildCompressEndpoint(url)
  if (endpoint === '') return { ok: false, status: 0, message: 'no proxy URL configured' }
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), normalizeTimeout(timeoutMs))
  timer.unref?.()
  const onAbort = () => controller.abort()
  signal?.addEventListener('abort', onAbort, { once: true })
  try {
    const response = await fetch(endpoint, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ messages: [{ role: 'user', content: 'ping' }], model: 'probe' }),
      redirect: 'error',
      signal: controller.signal,
    })
    if (!response.ok) {
      discardResponseBody(response)
      return { ok: false, status: response.status, message: `HTTP ${response.status}`, endpoint: maskEndpoint(endpoint) }
    }
    let data
    try {
      data = await readJsonBounded(response)
    } catch {
      return { ok: false, status: response.status, message: 'answered, but not with JSON', endpoint: maskEndpoint(endpoint) }
    }
    if (!Array.isArray(data?.messages)) return { ok: false, status: response.status, message: 'answered, but the response has no messages[]', endpoint: maskEndpoint(endpoint) }
    const counts = headroomStats(data)
    const saved = counts.tokens_saved || 0
    return {
      ok: true,
      status: response.status,
      message: saved > 0 ? `the service answered and reported ${saved} token(s) saved on a one-line ping` : 'the service answered the contract',
      endpoint: maskEndpoint(endpoint),
      stats: counts,
    }
  } catch (error) {
    if (error?.name === 'AbortError') return { ok: false, status: 0, message: `no answer within ${normalizeTimeout(timeoutMs)}ms`, endpoint: maskEndpoint(endpoint) }
    return { ok: false, status: 0, message: describeFetchError(error), endpoint: maskEndpoint(endpoint) }
  } finally {
    clearTimeout(timer)
    signal?.removeEventListener?.('abort', onAbort)
  }
}
