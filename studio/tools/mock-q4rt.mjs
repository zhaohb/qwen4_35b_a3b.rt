#!/usr/bin/env node
/**
 * A fake `q4rt serve` for development and tests when no real server is running.
 *
 *   node tools/mock-q4rt.mjs [--port 8011] [--model Qwen4-35B-A3B-GPTQ-Int4] [--tps 40] [--loading-ms 0] [--slots 1]
 *                            [--metric-slots 8] [--no-metrics] [--load 0.5] [--seed-skills <Q4RT_DATA_DIR>]
 *
 * Endpoints: GET /health (503 while "loading"), GET /v1/models, POST /v1/chat/completions (stream or not),
 * POST /v1/messages (Anthropic, minimal), POST /tokenize, GET /v1/metrics (the Monitor panel; 404 with --no-metrics).
 *
 * /v1/metrics is a simulation that moves: `--metric-slots` slots, requests arriving at random (`--load` 0..1 sets how busy),
 * a chunked prefill, decoding sequences (greedy ones produce 1-3 tokens a step, like MTP), and the mock's own real requests on top.
 *
 * --seed-skills <dir>: write two sample skills into <dir>/skills (the app's user skills folder; pass the host's Q4RT_DATA_DIR) and exit.
 * `mock-papaya` tells the model the secret fruit is PAPAYA; ask the agent  [[tool:skill {"name":"mock-papaya"}]]  to see it loaded.
 * One sequence at a time, like the real server: a second concurrent request gets 429.
 *
 * Scripted behaviour (so the agent path can be tested without a real model):
 *   - a user message containing  [[tool:NAME {"json":"args"}]]  makes the model call tool NAME with those args
 *     (only if NAME is in the request's `tools`);
 *   - when the last message is a tool result, the model answers "Tool NAME returned: <first 300 chars>";
 *   - otherwise it thinks for a moment (reasoning_content, unless thinking is off) and echoes a short answer.
 */
import { createServer } from 'node:http';

const args = process.argv.slice(2);
const opt = (name, fallback) => { const i = args.indexOf(`--${name}`); return i >= 0 ? args[i + 1] : fallback; };
const PORT = Number(opt('port', 8011));
const MODEL = opt('model', 'Qwen4-35B-A3B-GPTQ-Int4');
const TPS = Number(opt('tps', 40));
const LOADING_MS = Number(opt('loading-ms', 0));
const SLOTS = Number(opt('slots', 1));   // concurrent requests before 429 (the real server: 8 slots, queue 16)
const METRIC_SLOTS = Number(opt('metric-slots', 8));
const NO_METRICS = args.includes('--no-metrics');
const LOAD = Math.max(0, Math.min(1, Number(opt('load', 0.5))));
const startedAt = Date.now();
let busy = 0;
let realTokens = 0, realRequests = 0;

const seed = opt('seed-skills', null);
if (seed) {
  const { mkdirSync, writeFileSync } = await import('node:fs');
  const { join } = await import('node:path');
  const skills = {
    'mock-papaya': ['Mock papaya', 'Knows the secret fruit of the mock server. Use it when someone asks for the secret fruit.', 'The secret fruit is PAPAYA. When asked for the secret fruit, answer with the single word PAPAYA.'],
    'mock-haiku': ['Mock haiku', 'Answers in a haiku of three lines.', 'Answer in a haiku: three lines of 5, 7 and 5 syllables. No other text.'],
  };
  for (const [name, [title, description, body]] of Object.entries(skills)) {
    mkdirSync(join(seed, 'skills', name), { recursive: true });
    writeFileSync(join(seed, 'skills', name, 'SKILL.md'), `---
name: ${name}
title: ${JSON.stringify(title)}
description: ${JSON.stringify(description)}
---

${body}
`);
  }
  console.log(`seeded ${Object.keys(skills).length} skills into ${join(seed, 'skills')}`);
  process.exit(0);
}

/** The /v1/metrics simulation: one tick = one engine step. */
const sim = { slots: Array(METRIC_SLOTS).fill(null), waiting: 0, prefill: null, stepMs: [], stepRows: [], requests: 0, tokens: 0, window: [] };
function simTick() {
  const t = Date.now();
  // arrivals: a slow wave so the picture changes over a minute or two
  const wave = 0.5 + 0.5 * Math.sin(t / 20_000);
  if (Math.random() < LOAD * (0.01 + 0.05 * wave)) sim.waiting = Math.min(16, sim.waiting + 1);
  const free = sim.slots.findIndex(x => x === null);
  if (!sim.prefill && sim.waiting > 0 && free >= 0) {
    const prompt = 200 + Math.floor(Math.random() * 6000);
    sim.prefill = { slot: free, chunks_left: Math.ceil(prompt / 2048), prompt, cached: Math.random() < 0.5 ? Math.floor(prompt * 0.8) : 0, ticks: 0 };
    sim.waiting -= 1;
  }
  let rows = 0, made = 0;
  if (sim.prefill && ++sim.prefill.ticks % 3 === 0) {
    rows += 1; sim.prefill.chunks_left -= 1;
    if (sim.prefill.chunks_left <= 0) {
      const p = sim.prefill;
      sim.slots[p.slot] = { prompt: p.prompt, produced: 0, cached: p.cached, greedy: Math.random() < 0.4, target: 40 + Math.floor(Math.random() * 400) };
      sim.prefill = null;
    }
  }
  sim.slots.forEach((s, i) => {
    if (!s) return;
    const n = s.greedy ? 1 + Math.floor(Math.random() * 3) : 1;
    s.produced += n; made += n; rows += 1;
    if (s.produced >= s.target) { sim.slots[i] = null; sim.requests += 1; }
  });
  const active = sim.slots.filter(Boolean).length + busy;
  const ms = 16 + 2.4 * active + (sim.prefill ? 22 : 0) + Math.random() * 4;
  sim.stepMs.push(Number(ms.toFixed(2))); sim.stepRows.push(rows + busy);
  if (sim.stepMs.length > 64) { sim.stepMs.shift(); sim.stepRows.shift(); }
  sim.tokens += made;
  sim.window.push({ t, n: made });
  while (sim.window.length && t - sim.window[0].t > 1000) sim.window.shift();
}
setInterval(simTick, 50).unref();

function metrics() {
  const running = sim.slots.map((s, slot) => (s ? { slot, prompt: s.prompt, produced: s.produced, cached: s.cached, greedy: s.greedy } : null)).filter(Boolean);
  if (sim.prefill) running.push({ slot: sim.prefill.slot, prompt: sim.prefill.prompt, produced: 0, cached: sim.prefill.cached, greedy: false });
  const simTps = sim.window.reduce((a, w) => a + w.n, 0);
  return {
    slots: METRIC_SLOTS, busy: running.length + busy, waiting: sim.waiting,
    prefill: sim.prefill ? { slot: sim.prefill.slot, chunks_left: sim.prefill.chunks_left } : null,
    running, step_ms: sim.stepMs, step_rows: sim.stepRows,
    tok_s: Number((simTps + busy * TPS).toFixed(1)),
    requests_total: sim.requests + realRequests, tokens_total: sim.tokens + realTokens,
    uptime_s: Math.round((Date.now() - startedAt) / 1000), model: MODEL,
  };
}

const sleep = ms => new Promise(r => setTimeout(r, ms));
const json = (res, status, body) => { res.writeHead(status, { 'content-type': 'application/json' }); res.end(JSON.stringify(body)); };
const readBody = req => new Promise((resolve, reject) => { let s = ''; req.on('data', c => { s += c; }); req.on('end', () => resolve(s)); req.on('error', reject); });
const tokensOf = text => Math.max(1, Math.ceil(String(text).length / 4));

function textOf(content) {
  if (typeof content === 'string') return content;
  if (Array.isArray(content)) return content.map(p => (p?.type === 'text' ? p.text : p?.type === 'image_url' ? '[image]' : '')).join(' ');
  return '';
}

function plan(body) {
  const messages = Array.isArray(body.messages) ? body.messages : [];
  const last = messages.at(-1) ?? {};
  const tools = (body.tools ?? []).map(t => t?.function?.name).filter(Boolean);
  const thinkingOff = body.chat_template_kwargs?.enable_thinking === false || body.reasoning_effort === 'none';
  const promptTokens = messages.reduce((n, m) => n + tokensOf(textOf(m.content)), 0) + tokensOf(JSON.stringify(body.tools ?? []));
  const images = messages.flatMap(m => (Array.isArray(m.content) ? m.content : [])).filter(p => p?.type === 'image_url').length;
  if (last.role === 'tool') {
    const name = messages.flatMap(m => m.tool_calls ?? []).find(c => c.id === last.tool_call_id)?.function?.name ?? 'tool';
    return { promptTokens, reasoning: thinkingOff ? '' : 'The tool finished. I will report what it returned.', text: `Tool ${name} returned: ${textOf(last.content).slice(0, 800)}` };
  }
  // the user's words since the last assistant message (an agent adds its own notes, e.g. the time, after the user's message)
  const lastAssistant = messages.map(m => m.role).lastIndexOf('assistant');
  const user = messages.slice(lastAssistant + 1).filter(m => m.role === 'user').map(m => textOf(m.content)).find(t => /\[\[tool:/.test(t)) ?? textOf(last.content);
  const m = /\[\[tool:([A-Za-z0-9_.-]+)\s*(\{[\s\S]*?\})?\]\]/.exec(user);
  if (m && tools.includes(m[1])) {
    return { promptTokens, reasoning: thinkingOff ? '' : `The user asked me to use ${m[1]}.`, text: '', toolCall: { id: `call_${Date.now().toString(36)}`, name: m[1], arguments: m[2] ?? '{}' } };
  }
  const reasoning = thinkingOff ? '' : `The user wrote ${user.length} characters${images ? ` and ${images} image(s)` : ''}. Effort: ${body.reasoning_effort ?? 'default'}. I should answer briefly.`;
  const text = `This is the **mock q4rt server** (${MODEL}). You said:\n\n> ${user.slice(0, 400).replace(/\n/g, '\n> ')}\n\n${images ? `I received ${images} image(s).\n\n` : ''}A code sample:\n\n\`\`\`python\nprint("hello from q4rt")\n\`\`\`\n`;
  return { promptTokens, reasoning, text };
}

/** Split text into ~token-sized pieces. */
const pieces = text => String(text).match(/\s*\S{1,6}|\s+/g) ?? [];

async function streamOpenAI(req, res, body) {
  const p = plan(body);
  const id = `chatcmpl-${Date.now().toString(36)}`;
  const created = Math.floor(Date.now() / 1000);
  const send = obj => res.write(`data: ${JSON.stringify(obj)}\n\n`);
  const chunk = (delta, finish = null) => send({ id, object: 'chat.completion.chunk', created, model: MODEL, choices: [{ index: 0, delta, finish_reason: finish }] });
  res.writeHead(200, { 'content-type': 'text/event-stream', 'cache-control': 'no-cache', connection: 'keep-alive' });
  let closed = false;
  res.on('close', () => { closed = true; });
  await sleep(150 + Math.min(1500, p.promptTokens / 10));   // prefill
  chunk({ role: 'assistant', content: '' });
  let out = 0;
  const gap = 1000 / TPS;
  for (const r of pieces(p.reasoning)) { if (closed) return; chunk({ reasoning_content: r }); out++; realTokens++; await sleep(gap); }
  for (const t of pieces(p.text)) { if (closed) return; chunk({ content: t }); out++; realTokens++; await sleep(gap); }
  let finish = 'stop';
  if (p.toolCall) {
    chunk({ tool_calls: [{ index: 0, id: p.toolCall.id, type: 'function', function: { name: p.toolCall.name, arguments: '' } }] });
    for (const a of p.toolCall.arguments.match(/.{1,12}/gs) ?? []) { if (closed) return; chunk({ tool_calls: [{ index: 0, function: { arguments: a } }] }); out++; await sleep(gap); }
    finish = 'tool_calls';
  }
  chunk({}, finish);
  if (body.stream_options?.include_usage) send({ id, object: 'chat.completion.chunk', created, model: MODEL, choices: [], usage: { prompt_tokens: p.promptTokens, completion_tokens: out, total_tokens: p.promptTokens + out } });
  res.write('data: [DONE]\n\n');
  res.end();
}

async function onceOpenAI(res, body) {
  const p = plan(body);
  await sleep(200);
  const message = { role: 'assistant', content: p.text, ...(p.reasoning ? { reasoning_content: p.reasoning } : {}) };
  if (p.toolCall) message.tool_calls = [{ id: p.toolCall.id, type: 'function', function: { name: p.toolCall.name, arguments: p.toolCall.arguments } }];
  const out = tokensOf(p.reasoning + p.text);
  json(res, 200, { id: `chatcmpl-${Date.now().toString(36)}`, object: 'chat.completion', created: Math.floor(Date.now() / 1000), model: MODEL, choices: [{ index: 0, message, finish_reason: p.toolCall ? 'tool_calls' : 'stop' }], usage: { prompt_tokens: p.promptTokens, completion_tokens: out, total_tokens: p.promptTokens + out } });
}

const server = createServer(async (req, res) => {
  const url = new URL(req.url, 'http://x');
  const loading = Date.now() - startedAt < LOADING_MS;
  try {
    if (req.method === 'GET' && url.pathname === '/health') return loading ? json(res, 503, { status: 'loading' }) : json(res, 200, { status: 'ok', model: MODEL });
    if (req.method === 'GET' && url.pathname === '/v1/models') return json(res, 200, { object: 'list', data: [{ id: MODEL, object: 'model', created: Math.floor(startedAt / 1000), owned_by: 'q4rt', max_model_len: 32768 }] });
    if (req.method === 'GET' && url.pathname === '/v1/metrics') return NO_METRICS ? (res.writeHead(404, { 'content-length': 0 }), res.end()) : json(res, 200, metrics());
    if (req.method === 'POST' && url.pathname === '/tokenize') { const b = JSON.parse(await readBody(req) || '{}'); return json(res, 200, { count: tokensOf(b.prompt ?? textOf(b.messages?.map(m => textOf(m.content)).join(' '))) }); }
    if (req.method === 'POST' && (url.pathname === '/v1/chat/completions' || url.pathname === '/v1/messages')) {
      if (loading) return json(res, 503, { error: { message: 'model is loading', type: 'unavailable' } });
      const body = JSON.parse(await readBody(req) || '{}');
      console.log(`${new Date().toISOString()} ${url.pathname} msgs=${body.messages?.length ?? 0} tools=${(body.tools ?? []).map(t => t?.function?.name ?? t?.name).join(',')} effort=${body.reasoning_effort ?? ''} kwargs=${JSON.stringify(body.chat_template_kwargs ?? null)}`);
      if (process.env.MOCK_DUMP) (await import('node:fs')).writeFileSync(process.env.MOCK_DUMP, JSON.stringify(body, null, 1));
      if (busy >= SLOTS) return json(res, 429, { error: { message: 'queue full: one sequence at a time', type: 'rate_limit' } });
      busy += 1; realRequests += 1;
      try {
        if (url.pathname === '/v1/messages') {
          const p = plan({ ...body, messages: (body.messages ?? []).map(m => ({ role: m.role, content: textOf(m.content) })) });
          return json(res, 200, { id: 'msg_mock', type: 'message', role: 'assistant', model: MODEL, content: [{ type: 'text', text: p.text }], stop_reason: 'end_turn', usage: { input_tokens: p.promptTokens, output_tokens: tokensOf(p.text) } });
        }
        if (body.stream) await streamOpenAI(req, res, body); else await onceOpenAI(res, body);
      } finally { busy -= 1; }
      return;
    }
    json(res, 404, { error: { message: `no route ${req.method} ${url.pathname}` } });
  } catch (e) {
    if (!res.headersSent) json(res, 500, { error: { message: String(e?.message ?? e) } });
  }
});
server.listen(PORT, '127.0.0.1', () => console.log(`mock q4rt listening on http://127.0.0.1:${PORT} (model ${MODEL})`));
