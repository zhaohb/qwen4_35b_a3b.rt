#!/usr/bin/env node
/**
 * Fire N concurrent streaming chat requests at a q4rt server and report how each ended (to see the queue limit / 429).
 *   node tools/flood-q4rt.mjs [--base http://127.0.0.1:8011/v1] [--n 20] [--max-tokens 300] [--model qwen4-35b-a3b]
 * Thinking is off and each request is short; nothing is retried.
 */
const args = process.argv.slice(2);
const opt = (name, fallback) => { const i = args.indexOf(`--${name}`); return i >= 0 ? args[i + 1] : fallback; };
const BASE = opt('base', 'http://127.0.0.1:8011/v1');
const N = Number(opt('n', 20));
const MAX = Number(opt('max-tokens', 300));
const MODEL = opt('model', 'qwen4-35b-a3b');
const t0 = Date.now();
const secs = () => ((Date.now() - t0) / 1000).toFixed(1);

async function one(i) {
  const started = Date.now();
  let res;
  try {
    res = await fetch(`${BASE}/chat/completions`, {
      method: 'POST', headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ model: MODEL, stream: true, max_tokens: MAX, temperature: 0.7, chat_template_kwargs: { enable_thinking: false }, messages: [{ role: 'user', content: `Request ${i}: list ${Math.ceil(MAX / 12)} animals, one per line.` }] }),
    });
  } catch (e) { return { i, status: 'fetch-error', error: e?.cause?.code ?? e.message, s: secs() }; }
  if (!res.ok) return { i, status: res.status, body: (await res.text()).slice(0, 200), s: secs() };
  let chunks = 0, error = null, buf = '';
  const dec = new TextDecoder();
  for await (const part of res.body) {
    buf += dec.decode(part, { stream: true });
    let k;
    while ((k = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, k).trim(); buf = buf.slice(k + 1);
      if (!line.startsWith('data:') || line === 'data: [DONE]') continue;
      try { const j = JSON.parse(line.slice(5)); if (j.error) error = j.error; if (j.choices?.[0]?.delta?.content) chunks++; } catch { /* partial */ }
    }
  }
  return { i, status: res.status, chunks, error, ms: Date.now() - started, s: secs() };
}

const results = await Promise.all(Array.from({ length: N }, (_, i) => one(i)));
const by = {};
for (const r of results) by[r.status] = (by[r.status] ?? 0) + 1;
for (const r of results) console.log(JSON.stringify(r));
console.log('summary', JSON.stringify(by), `total ${secs()} s`);
