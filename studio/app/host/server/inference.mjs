/**
 * The direct chat path (no agent): one request to the connection's server, streamed back to the page as NDJSON frames.
 * Frame names follow Strata's /api/chat/stream (`start`, `reasoning`, `delta`, `stats`, `context`, `done`, `error`) so the
 * agent path and the direct path render with the same components. Rewritten for Q4RT Studio.
 *
 * Measurements (all from the stream, on the host):
 *   ttftMs   request sent -> first reasoning or text token
 *   tps      output tokens / (last token - first token); output tokens from `usage` when the server reports it,
 *            else one per streamed chunk
 */
import { authHeaders } from './model-providers.mjs';

const OPENAI_SAMPLING = ['temperature', 'top_p', 'max_tokens', 'presence_penalty', 'frequency_penalty', 'seed'];
const EXTRA_SAMPLING = ['top_k', 'min_p', 'repetition_penalty'];
export const THINKING_LEVELS = ['off', 'low', 'medium', 'high', 'xhigh'];

/** Request fields for the thinking level, by the connection's reasoning format. */
export function thinkingFields(conn, level) {
  const l = THINKING_LEVELS.includes(level) ? level : null;
  if (!l) return {};
  if (conn.reasoningFormat === 'q4rt') {
    return l === 'off'
      ? { reasoning_effort: 'none', chat_template_kwargs: { enable_thinking: false } }
      : { reasoning_effort: l, chat_template_kwargs: { enable_thinking: true } };
  }
  if (conn.reasoningFormat === 'effort') return { reasoning_effort: l === 'off' ? 'none' : l === 'xhigh' ? 'high' : l };
  return {};
}

export function samplingFields(conn, sampling = {}) {
  const out = {};
  const names = conn.reasoningFormat === 'q4rt' ? [...OPENAI_SAMPLING, ...EXTRA_SAMPLING] : OPENAI_SAMPLING;
  for (const k of names) {
    const v = sampling[k];
    if (v === null || v === undefined || v === '') continue;
    const n = Number(v);
    if (Number.isFinite(n)) out[k] = k === 'max_tokens' || k === 'seed' || k === 'top_k' ? Math.floor(n) : n;
  }
  return out;
}

/** Read an SSE body: calls onEvent(eventName, dataString) for each event. */
async function readSse(body, onEvent, signal) {
  const decoder = new TextDecoder();
  let buf = '';
  for await (const chunk of body) {
    if (signal?.aborted) break;
    buf += decoder.decode(chunk, { stream: true });
    let i;
    while ((i = buf.search(/\r?\n\r?\n/)) >= 0) {
      const raw = buf.slice(0, i);
      buf = buf.slice(i).replace(/^\r?\n\r?\n/, '');
      let event = 'message';
      const data = [];
      for (const line of raw.split(/\r?\n/)) {
        if (line.startsWith(':')) continue;
        if (line.startsWith('event:')) event = line.slice(6).trim();
        else if (line.startsWith('data:')) data.push(line.slice(5).replace(/^ /, ''));
      }
      if (data.length) onEvent(event, data.join('\n'));
    }
  }
}

class Meter {
  constructor(emit) { this.emit = emit; this.started = Date.now(); this.first = null; this.last = null; this.chunks = 0; this.lastStats = 0; }
  token() {
    const now = Date.now();
    this.first ??= now; this.last = now; this.chunks += 1;
    if (now - this.lastStats >= 500 && now - this.first >= 500) {
      this.lastStats = now;
      this.emit({ type: 'stats', tokensOut: this.chunks, tps: +(this.chunks / ((now - this.first) / 1000)).toFixed(1), ttftMs: this.first - this.started, source: 'stream' });
    }
  }
  result(tokensOut) {
    const out = tokensOut ?? this.chunks;
    const decode = this.first && this.last ? (this.last - this.first) / 1000 : 0;
    return { ttftMs: this.first ? this.first - this.started : null, durationMs: Date.now() - this.started, tps: out > 1 && decode > 0.05 ? +((out - 1) / decode).toFixed(1) : null };
  }
}

function httpError(status, text) {
  let message = text;
  try { const j = JSON.parse(text); message = j?.error?.message ?? j?.message ?? text; } catch { /* plain text */ }
  if (status === 429) return { type: 'error', code: 'ENGINE_BUSY', status, message: 'The engine is busy: its request queue is full. Try again in a moment.', details: String(message).slice(0, 400) };
  if (status === 503) return { type: 'error', code: 'ENGINE_LOADING', status, message: 'The engine is still loading the model. Try again when it is ready.', details: String(message).slice(0, 400) };
  if (status === 401 || status === 403) return { type: 'error', code: 'AUTH', status, message: 'The server rejected the credentials. Check the connection in Settings.', details: String(message).slice(0, 400) };
  return { type: 'error', code: `HTTP_${status}`, status, message: `The server answered HTTP ${status}: ${String(message).slice(0, 300)}` };
}

/** Messages for an Anthropic request: system text apart, image_url parts as base64 image blocks. */
function anthropicMessages(messages) {
  const system = messages.filter(m => m.role === 'system').map(m => (typeof m.content === 'string' ? m.content : '')).join('\n\n');
  const rest = messages.filter(m => m.role !== 'system').map(m => {
    if (typeof m.content === 'string') return { role: m.role, content: m.content };
    return {
      role: m.role, content: (m.content ?? []).map(p => {
        if (p.type === 'text') return { type: 'text', text: p.text };
        const d = /^data:([^;]+);base64,(.+)$/.exec(p.image_url?.url ?? '');
        return d ? { type: 'image', source: { type: 'base64', media_type: d[1], data: d[2] } } : null;
      }).filter(Boolean),
    };
  });
  return { system, messages: rest };
}

/**
 * Stream one reply. `emit(frame)` receives the frames. Resolves with the final frame.
 * @param {{conn:object, model:string, messages:Array, sampling?:object, thinking?:string, contextMax?:number, signal?:AbortSignal, emit:(f:object)=>void, fetchImpl?:typeof fetch}} o
 */
export async function streamChat({ conn, model, messages, sampling = {}, thinking = null, contextMax = null, signal, emit, fetchImpl = fetch }) {
  emit({ type: 'start', model, connectionId: conn.id, contextMax, agent: false });
  const meter = new Meter(emit);
  const system = String(sampling.systemPrompt ?? '').trim();
  const msgs = system && !messages.some(m => m.role === 'system') ? [{ role: 'system', content: system }, ...messages] : messages;
  let usage = null, finishReason = null;
  let res;
  try {
    if (conn.protocol === 'anthropic') {
      const { system: sys, messages: am } = anthropicMessages(msgs);
      const body = { model, messages: am, ...(sys ? { system: sys } : {}), max_tokens: Number(sampling.max_tokens) > 0 ? Math.floor(sampling.max_tokens) : 4096, stream: true,
        ...(Number.isFinite(Number(sampling.temperature)) ? { temperature: Number(sampling.temperature) } : {}),
        ...(thinking && thinking !== 'off' && conn.reasoningFormat !== 'none' ? { thinking: { type: 'enabled', budget_tokens: { low: 1024, medium: 4096, high: 8192, xhigh: 16384 }[thinking] ?? 4096 } } : {}) };
      res = await fetchImpl(`${conn.baseUrl}/messages`, { method: 'POST', headers: { 'content-type': 'application/json', 'anthropic-version': '2023-06-01', ...authHeaders(conn) }, body: JSON.stringify(body), signal });
    } else if (conn.protocol === 'openai-responses') {
      const body = { model, input: msgs.map(m => ({ role: m.role, content: typeof m.content === 'string' ? m.content : (m.content ?? []).map(p => (p.type === 'text' ? { type: 'input_text', text: p.text } : { type: 'input_image', image_url: p.image_url?.url })) })), stream: true,
        ...(Number(sampling.max_tokens) > 0 ? { max_output_tokens: Math.floor(sampling.max_tokens) } : {}),
        ...(thinking && thinking !== 'off' && conn.reasoningFormat === 'effort' ? { reasoning: { effort: thinking === 'xhigh' ? 'high' : thinking } } : {}) };
      res = await fetchImpl(`${conn.baseUrl}/responses`, { method: 'POST', headers: { 'content-type': 'application/json', ...authHeaders(conn) }, body: JSON.stringify(body), signal });
    } else {
      const body = { model, messages: msgs, stream: true, stream_options: { include_usage: true }, ...samplingFields(conn, sampling), ...thinkingFields(conn, thinking) };
      res = await fetchImpl(`${conn.baseUrl}/chat/completions`, { method: 'POST', headers: { 'content-type': 'application/json', ...authHeaders(conn) }, body: JSON.stringify(body), signal });
    }
  } catch (e) {
    if (signal?.aborted) { const f = { type: 'done', finishReason: 'aborted', cancelled: true, ...meter.result(0), tokensIn: null, tokensOut: null, usageSource: 'unavailable', model }; emit(f); return f; }
    const f = { type: 'error', code: 'UNREACHABLE', message: `The server at ${conn.baseUrl} is not reachable. Is q4rt serve running?`, details: String(e?.cause?.code ?? e?.message ?? e) };
    emit(f); return f;
  }
  if (!res.ok) { const f = httpError(res.status, await res.text().catch(() => '')); emit(f); return f; }

  try {
    await readSse(res.body, (event, data) => {
      if (data === '[DONE]') return;
      let j; try { j = JSON.parse(data); } catch { return; }
      if (conn.protocol === 'anthropic') {
        if (j.type === 'message_start') usage = { tokensIn: j.message?.usage?.input_tokens ?? null, tokensOut: 0 };
        else if (j.type === 'content_block_delta') {
          if (j.delta?.type === 'thinking_delta' && j.delta.thinking) { meter.token(); emit({ type: 'reasoning', text: j.delta.thinking }); }
          else if (j.delta?.type === 'text_delta' && j.delta.text) { meter.token(); emit({ type: 'delta', text: j.delta.text }); }
        } else if (j.type === 'message_delta') { finishReason = j.delta?.stop_reason ?? finishReason; if (j.usage?.output_tokens != null) usage = { ...(usage ?? {}), tokensOut: j.usage.output_tokens }; }
        else if (j.type === 'error') throw new Error(j.error?.message ?? 'stream error');
        return;
      }
      if (conn.protocol === 'openai-responses') {
        if (j.type === 'response.output_text.delta' && j.delta) { meter.token(); emit({ type: 'delta', text: j.delta }); }
        else if (/^response\.reasoning(_summary)?_text\.delta$/.test(j.type) && j.delta) { meter.token(); emit({ type: 'reasoning', text: j.delta }); }
        else if (j.type === 'response.completed') { const u = j.response?.usage; if (u) usage = { tokensIn: u.input_tokens ?? null, tokensOut: u.output_tokens ?? null }; finishReason = 'stop'; }
        return;
      }
      // a server that fails mid-stream sends {"error": {...}} as an SSE event (q4rt does)
      if (j.error) throw Object.assign(new Error(j.error.message ?? String(j.error)), { serverError: true });
      const choice = j.choices?.[0];
      const d = choice?.delta ?? {};
      const reasoning = d.reasoning_content ?? d.reasoning;
      if (typeof reasoning === 'string' && reasoning) { meter.token(); emit({ type: 'reasoning', text: reasoning }); }
      if (typeof d.content === 'string' && d.content) { meter.token(); emit({ type: 'delta', text: d.content }); }
      if (choice?.finish_reason) finishReason = choice.finish_reason;
      if (j.usage) usage = { tokensIn: j.usage.prompt_tokens ?? null, tokensOut: j.usage.completion_tokens ?? null };
    }, signal);
  } catch (e) {
    if (!signal?.aborted) {
      const f = e?.serverError
        ? { type: 'error', code: 'SERVER_ERROR', message: 'The server reported an error while answering.', details: String(e.message) }
        : { type: 'error', code: 'STREAM', message: 'The reply stream broke off.', details: String(e?.message ?? e) };
      emit(f); return f;
    }
  }
  const aborted = !!signal?.aborted;
  const tokensOut = usage?.tokensOut ?? null;
  const m = meter.result(tokensOut ?? undefined);
  const f = {
    type: 'done', model, ...m,
    tokensIn: usage?.tokensIn ?? null, tokensOut: tokensOut ?? meter.chunks, usageSource: usage ? 'reported' : 'estimated',
    finishReason: aborted ? 'aborted' : finishReason === 'length' || finishReason === 'max_tokens' ? 'length' : 'stop',
    ...(aborted ? { cancelled: true } : {}),
    contextTokens: usage?.tokensIn != null ? usage.tokensIn + (tokensOut ?? 0) : null, contextMax,
  };
  emit(f);
  return f;
}
