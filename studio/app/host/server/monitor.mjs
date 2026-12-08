/**
 * The Monitor panel's server side: `GET {base}/metrics` of a q4rt server, normalised, plus a short history (the last five minutes of samples)
 * so the panel can draw tok/s and step time over time. Only polled while the panel is open (the page asks once a second).
 *
 * q4rt's answer: {slots, busy, waiting, prefill: {slot, chunks_left} | null, running: [{slot, prompt, produced, cached, greedy}],
 *                 step_ms: [last 64], step_rows: [last 64], tok_s, requests_total, tokens_total, uptime_s, model}
 * A server without the endpoint (404) is reported as `reason: 'no-endpoint'`; the panel then shows only what the app measured itself.
 *
 * With the MoE offload the answer also has `offload`: cumulative expert uses by tier {t0, t1, prefetched, disk}, prefetch_reads, stall_s
 * (seconds the engine waited for reads), layers, experts, t0_per_layer, heat_ranked, t1_slots, t1_used, t0_gb, t1_gb, budget_gb,
 * allocated_gb. The shares over the last sample interval come from two samples (`offload.recent`). `GET {base}/metrics/experts` has the
 * per-layer detail: counts[layer][expert] (uses), tiers[layer][expert] (0 T0, 1 T1, 2 disk), layer_uses[layer] = [t0, t1, prefetched, disk].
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
    offload: normalizeOffload(body.offload),
  };
}

const TIERS = ['t0', 't1', 'prefetched', 'disk'];

/** The `offload` part of /metrics (null without the offload or when malformed). */
export function normalizeOffload(o) {
  if (!o || typeof o !== 'object' || Array.isArray(o) || !o.uses || typeof o.uses !== 'object') return null;
  const uses = Object.fromEntries(TIERS.map(k => [k, Math.max(0, num(o.uses[k], 0))]));
  return {
    uses, prefetchReads: num(o.prefetch_reads), stallS: num(o.stall_s), layers: num(o.layers), experts: num(o.experts), t0PerLayer: num(o.t0_per_layer),
    heatRanked: o.heat_ranked === true, t1Slots: num(o.t1_slots), t1Used: num(o.t1_used), t0Gb: num(o.t0_gb), t1Gb: num(o.t1_gb),
    budgetGb: num(o.budget_gb), allocatedGb: num(o.allocated_gb), recent: null,
  };
}

/** Shares (%) of the uses between two cumulative samples and the read wait in ms per second; null when nothing ran in between. */
export function offloadRecent(prev, cur, dtMs) {
  if (!prev || !cur || dtMs <= 0) return null;
  const d = Object.fromEntries(TIERS.map(k => [k, cur.uses[k] - prev.uses[k]]));
  const total = TIERS.reduce((a, k) => a + d[k], 0);
  if (total <= 0 || TIERS.some(k => d[k] < 0)) return null;   // idle, or the server restarted
  const pct = k => (100 * d[k]) / total;
  const stall = cur.stallS !== null && prev.stallS !== null ? Math.max(0, cur.stallS - prev.stallS) : null;
  return { t0: pct('t0'), t1: pct('t1'), prefetched: pct('prefetched'), disk: pct('disk'), uses: total, stallMsPerS: stall !== null ? (stall * 1000) / (dtMs / 1000) : null };
}

/** /metrics/experts -> {layers, experts, counts, tiers, layerUses} with every row the right length (null when malformed). */
export function normalizeExperts(b) {
  if (!b || typeof b !== 'object') return null;
  const L = Math.round(num(b.layers, 0)), E = Math.round(num(b.experts, 0));
  if (L <= 0 || E <= 0 || L > 512 || E > 4096) return null;
  const rows = (v, fill) => Array.from({ length: L }, (_, l) => Array.from({ length: E }, (_, e) => num(Array.isArray(v?.[l]) ? v[l][e] : null, fill)));
  return {
    layers: L, experts: E, counts: rows(b.counts, 0), tiers: rows(b.tiers, 2),
    layerUses: Array.from({ length: L }, (_, l) => Array.from({ length: 4 }, (_, k) => num(Array.isArray(b.layer_uses?.[l]) ? b.layer_uses[l][k] : null, 0))),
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
  /** connectionId -> { samples: [{t, tokS, stepMs, busy, waiting, diskPct, stallMsPerS}], last: snapshot, lastTokens: {t, total},
   *  lastOffload: {t, o}, recent: the last non-idle shares, experts: {at, data} } */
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
          if (m.offload) {
            const r = s.lastOffload ? offloadRecent(s.lastOffload.o, m.offload, started - s.lastOffload.t) : null;
            if (r) s.recent = r;
            m.offload.recent = s.recent ?? null;
            m.offload.idle = !r;
            s.lastOffload = { t: started, o: m.offload };
          }
          out.available = true; out.metrics = m; out.slots = slotStates(m);
        }
      }
    } catch (e) {
      out.reason = 'unreachable'; out.latencyMs = now() - started;
      out.message = `The server at ${conn.baseUrl} is not reachable (${e?.cause?.code ?? e?.name ?? e?.message}).`;
    }
    const m = out.metrics;
    const live = m?.offload && !m.offload.idle ? m.offload.recent : null;
    s.samples.push({ t: started, tokS: m?.tokS ?? null, stepMs: m ? mean(m.stepMs) : null, busy: m?.busy ?? null, waiting: m?.waiting ?? null,
      diskPct: live ? live.disk : null, stallMsPerS: live ? live.stallMsPerS : null });
    while (s.samples.length && started - s.samples[0].t > historyMs) s.samples.shift();
    out.history = s.samples.slice();
    s.last = out;
    return out;
  }

  /** The per-layer expert detail (`GET {base}/metrics/experts`), at most one request per 2 s per connection. */
  async function experts(connectionId) {
    const conn = providers.must(connectionId);
    const s = state.get(conn.id) ?? { samples: [], last: null, lastTokens: null };
    state.set(conn.id, s);
    if (s.experts && now() - s.experts.at < 2000) return s.experts.data;
    const url = `${conn.baseUrl.replace(/\/+$/, '')}/metrics/experts`;
    let data;
    try {
      const res = await fetchImpl(url, { headers: conn.apiKey ? { authorization: `Bearer ${conn.apiKey}` } : {}, signal: AbortSignal.timeout(5000) });
      const text = await res.text();
      let body = null; try { body = JSON.parse(text); } catch { /* below */ }
      const e = res.ok ? normalizeExperts(body) : null;
      data = e ? { available: true, at: now(), ...e } : { available: false, at: now(), reason: res.status === 404 ? 'no-offload' : 'bad-answer' };
    } catch (e) {
      data = { available: false, at: now(), reason: 'unreachable', message: String(e?.cause?.code ?? e?.message ?? e) };
    }
    s.experts = { at: now(), data };
    return data;
  }

  return { snapshot, experts };
}
