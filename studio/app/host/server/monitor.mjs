/**
 * The Monitor panel's server side: `GET {base}/metrics` of a q4rt server, normalised, plus a short history (the last five minutes of samples)
 * so the panel can draw tok/s and step time over time. Only polled while the panel is open (the page asks once a second).
 *
 * q4rt's answer: {slots, busy, waiting, prefill: {slot, chunks_left} | null, running: [{slot, prompt, produced, cached, greedy}],
 *                 step_ms: [last 64], step_rows: [last 64], tok_s, requests_total, tokens_total, uptime_s, model}
 * A server without the endpoint (404) is reported as `reason: 'no-endpoint'`; the panel then shows only what the app measured itself.
 */
import { serverRoot } from './model-providers.mjs';

const num = (v, fallback = null) => (typeof v === 'number' && Number.isFinite(v) ? v : fallback);
const nums = v => (Array.isArray(v) ? v.map(x => num(x)).filter(x => x !== null) : []);
const mean = xs => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null);

/** q4rt's /metrics body -> the shape the page uses (missing or odd fields become null / empty, never a crash). */
export function normalizeMetrics(body) {
  if (!body || typeof body !== 'object' || Array.isArray(body)) return null;
  const slots = Math.max(0, Math.min(256, Math.round(num(body.slots, 0))));
  const running = (Array.isArray(body.running) ? body.running : []).filter(r => r && typeof r === 'object').map(r => ({
    slot: Math.round(num(r.slot, -1)), prompt: num(r.prompt), produced: num(r.produced), cached: num(r.cached), greedy: r.greedy === true,
  })).filter(r => r.slot >= 0);
  const p = body.prefill && typeof body.prefill === 'object' ? { slot: Math.round(num(body.prefill.slot, -1)), chunksLeft: num(body.prefill.chunks_left) } : null;
  return {
    model: typeof body.model === 'string' ? body.model : null,
    slots, busy: num(body.busy, running.length), waiting: num(body.waiting, 0),
    prefill: p && p.slot >= 0 ? p : null,
    running,
    stepMs: nums(body.step_ms).slice(-64), stepRows: nums(body.step_rows).slice(-64),
    tokS: num(body.tok_s), requestsTotal: num(body.requests_total), tokensTotal: num(body.tokens_total), uptimeS: num(body.uptime_s),
  };
}

/** Slot boxes: idle / prefill / decoding for slots 0..n-1 (n = the server's slot count, at least every slot that is mentioned). */
export function slotStates(m) {
  if (!m) return [];
  const n = Math.max(m.slots, ...m.running.map(r => r.slot + 1), m.prefill ? m.prefill.slot + 1 : 0);
  return Array.from({ length: n }, (_, slot) => {
    const r = m.running.find(x => x.slot === slot) ?? null;
    if (m.prefill?.slot === slot) return { slot, state: 'prefill', chunksLeft: m.prefill.chunksLeft, ...(r ? { prompt: r.prompt, produced: r.produced, cached: r.cached, greedy: r.greedy } : {}) };
    if (r) return { slot, state: 'decoding', prompt: r.prompt, produced: r.produced, cached: r.cached, greedy: r.greedy };
    return { slot, state: 'idle' };
  });
}

export function createMonitor({ providers, fetchImpl = fetch, historyMs = 5 * 60_000, now = () => Date.now() }) {
  /** connectionId -> { samples: [{t, tokS, stepMs, busy, waiting}], last: snapshot, lastTokens: {t, total} } */
  const state = new Map();

  async function snapshot(connectionId) {
    const conn = providers.must(connectionId);
    const s = state.get(conn.id) ?? { samples: [], last: null, lastTokens: null };
    state.set(conn.id, s);
    if (s.last && now() - s.last.at < 500) return s.last;   // two windows polling share one request
    const url = `${conn.baseUrl.replace(/\/+$/, '')}/metrics`;
    const started = now();
    const out = { connectionId: conn.id, url, root: serverRoot(conn.baseUrl), at: started, latencyMs: null, available: false, reason: null, status: null, message: null, metrics: null, slots: [], history: [] };
    try {
      const res = await fetchImpl(url, { headers: conn.apiKey ? { authorization: `Bearer ${conn.apiKey}` } : {}, signal: AbortSignal.timeout(3000) });
      out.status = res.status; out.latencyMs = now() - started;
      const text = await res.text();
      if (res.status === 404) { out.reason = 'no-endpoint'; out.message = 'The server has no metrics endpoint.'; }
      else if (!res.ok) { out.reason = 'http'; out.message = `GET /metrics answered HTTP ${res.status}.`; }
      else {
        let body = null; try { body = JSON.parse(text); } catch { /* below */ }
        const m = normalizeMetrics(body);
        if (!m) { out.reason = 'bad-json'; out.message = 'The metrics endpoint did not answer with a JSON object.'; }
        else {
          // tok/s from the server; else from the growth of tokens_total since the previous sample
          if (m.tokS === null && m.tokensTotal !== null && s.lastTokens && started > s.lastTokens.t) m.tokS = Math.max(0, (m.tokensTotal - s.lastTokens.total) / ((started - s.lastTokens.t) / 1000));
          if (m.tokensTotal !== null) s.lastTokens = { t: started, total: m.tokensTotal };
          out.available = true; out.metrics = m; out.slots = slotStates(m);
        }
      }
    } catch (e) {
      out.reason = 'unreachable'; out.latencyMs = now() - started;
      out.message = `The server at ${conn.baseUrl} is not reachable (${e?.cause?.code ?? e?.name ?? e?.message}).`;
    }
    const m = out.metrics;
    s.samples.push({ t: started, tokS: m?.tokS ?? null, stepMs: m ? mean(m.stepMs) : null, busy: m?.busy ?? null, waiting: m?.waiting ?? null });
    while (s.samples.length && started - s.samples[0].t > historyMs) s.samples.shift();
    out.history = s.samples.slice();
    s.last = out;
    return out;
  }

  return { snapshot };
}
