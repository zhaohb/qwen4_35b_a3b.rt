/** Usage log: one JSON line per finished reply (<data>/usage.jsonl), and the aggregation the Usage dashboard shows. */
import { appendFileSync, existsSync, readFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';

export function createUsage({ directory }) {
  mkdirSync(directory, { recursive: true });
  const file = join(directory, 'usage.jsonl');
  return {
    record(entry) {
      const row = { at: new Date().toISOString(), ...entry };
      try { appendFileSync(file, JSON.stringify(row) + '\n'); } catch { /* usage is best effort */ }
    },
    rows({ days = 30 } = {}) {
      if (!existsSync(file)) return [];
      const since = Date.now() - days * 86400_000;
      return readFileSync(file, 'utf8').split('\n').filter(Boolean).map(l => { try { return JSON.parse(l); } catch { return null; } })
        .filter(r => r && Date.parse(r.at) >= since);
    },
    summary({ days = 30 } = {}) {
      const rows = this.rows({ days });
      const byDay = new Map(), byModel = new Map();
      const total = { replies: 0, tokensIn: 0, tokensOut: 0, agentTurns: 0, errors: 0 };
      const ttft = [], tps = [];
      for (const r of rows) {
        const day = r.at.slice(0, 10);
        const d = byDay.get(day) ?? { day, replies: 0, tokensIn: 0, tokensOut: 0 };
        const m = byModel.get(r.model ?? '?') ?? { model: r.model ?? '?', replies: 0, tokensIn: 0, tokensOut: 0, tpsSum: 0, tpsN: 0, ttftSum: 0, ttftN: 0 };
        for (const o of [d, m, total]) { o.replies += 1; o.tokensIn += r.tokensIn ?? 0; o.tokensOut += r.tokensOut ?? 0; }
        if (r.agent) total.agentTurns += 1;
        if (r.error) total.errors += 1;
        if (r.tps > 0) { m.tpsSum += r.tps; m.tpsN += 1; tps.push(r.tps); }
        if (r.ttftMs > 0) { m.ttftSum += r.ttftMs; m.ttftN += 1; ttft.push(r.ttftMs); }
        byDay.set(day, d); byModel.set(m.model, m);
      }
      const median = a => { if (!a.length) return null; const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; };
      const daysList = [];
      for (let i = days - 1; i >= 0; i--) { const day = new Date(Date.now() - i * 86400_000).toISOString().slice(0, 10); daysList.push(byDay.get(day) ?? { day, replies: 0, tokensIn: 0, tokensOut: 0 }); }
      return {
        days, total, medianTtftMs: median(ttft), medianTps: median(tps),
        byDay: daysList,
        byModel: [...byModel.values()].map(m => ({ model: m.model, replies: m.replies, tokensIn: m.tokensIn, tokensOut: m.tokensOut, avgTps: m.tpsN ? +(m.tpsSum / m.tpsN).toFixed(1) : null, avgTtftMs: m.ttftN ? Math.round(m.ttftSum / m.ttftN) : null })),
        recent: rows.slice(-50).reverse(),
      };
    },
  };
}
