import { useEffect, useState } from 'react';
import { api } from '../lib/api';
import type { Connection, Message, MonitorSnapshot, SlotState, UsageSummary } from '../lib/types';
import { useI18n } from '../i18n';
import { OffloadMonitor } from './OffloadMonitor';

/**
 * Monitor: a live view of the q4rt server (`GET {base}/metrics`, polled every second while the panel is open) next to what this app measured
 * itself (TTFT and tok/s per reply). Visual language after Strata's NativeMonitor / TelemetryPopover: cards, label/value rows, one-series
 * sparklines (area at 12 % + a 2 px line) with a hover readout. Without the endpoint the panel says so and keeps the client-side numbers.
 */
const fmt = (n: number | null | undefined, d = 0) => (typeof n === 'number' && Number.isFinite(n) ? n.toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d }) : '–');
const compact = (n: number | null | undefined) => (typeof n !== 'number' ? '–' : n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e4 ? `${(n / 1e3).toFixed(1)}k` : String(Math.round(n)));
const uptime = (s: number | null | undefined) => {
  if (typeof s !== 'number') return '–';
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = Math.floor(s % 60);
  return h ? `${h}h ${m}m` : m ? `${m}m ${sec}s` : `${sec}s`;
};

/** One series over time. `times` (ms) give the "ago" in the readout; without them the readout names the sample index. */
export function Spark({ values, times, unit, label, digits = 1, className = '' }: { values: (number | null)[]; times?: number[]; unit: string; label: string; digits?: number; className?: string }) {
  const { t } = useI18n();
  const [hover, setHover] = useState<number | null>(null);
  const W = 100, H = 32;
  const finite = values.filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
  const max = Math.max(1e-9, ...finite) * 1.1;
  const x = (i: number) => (values.length > 1 ? (i / (values.length - 1)) * W : W / 2);
  const y = (v: number) => H - 1 - (v / max) * (H - 3);
  // runs of finite values, so a gap (server not answering) stays a gap
  const runs: { i: number; v: number }[][] = [];
  values.forEach((v, i) => { if (typeof v === 'number' && Number.isFinite(v)) { if (!runs.length || runs.at(-1)!.at(-1)!.i !== i - 1) runs.push([]); runs.at(-1)!.push({ i, v }); } });
  const last = finite.at(-1);
  const hv = hover !== null ? values[hover] : null;
  const ago = hover !== null && times?.length ? Math.max(0, Math.round(((times.at(-1) ?? 0) - times[hover]) / 1000)) : null;
  return (
    <div className={`spark ${className}`}>
      <div className="spark-head"><span className="muted small">{label}</span><span className="spark-now">{last != null ? `${fmt(last, digits)} ${unit}` : '–'}</span></div>
      <div className="spark-plot" onMouseMove={e => { const r = e.currentTarget.getBoundingClientRect(); if (r.width && values.length) setHover(Math.round(Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)) * (values.length - 1))); }} onMouseLeave={() => setHover(null)}>
        <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" role="img" aria-label={label}>
          {!finite.length ? <path d={`M0,${H - 2} L${W},${H - 2}`} className="spark-empty" vectorEffect="non-scaling-stroke" /> : null}
          {runs.map((run, k) => {
            const line = run.map((p, j) => `${j ? 'L' : 'M'}${x(p.i).toFixed(2)},${y(p.v).toFixed(2)}`).join(' ');
            const area = `${line} L${x(run.at(-1)!.i).toFixed(2)},${H} L${x(run[0].i).toFixed(2)},${H} Z`;
            return <g key={k}><path d={area} className="spark-area" /><path d={line} className="spark-line" vectorEffect="non-scaling-stroke" /></g>;
          })}
          {hover !== null ? <line x1={x(hover)} x2={x(hover)} y1={0} y2={H} className="spark-cross" vectorEffect="non-scaling-stroke" /> : null}
        </svg>
        {hover !== null ? <span className="spark-readout">{hv != null ? `${fmt(hv, digits)} ${unit}` : t('no reading')}{ago != null ? ` · ${ago ? t('{0}s ago', ago) : t('now')}` : ''}</span> : null}
      </div>
    </div>
  );
}

function SlotBox({ s }: { s: SlotState }) {
  const { t } = useI18n();
  return (
    <div className={`slot slot-${s.state}`} data-state={s.state} title={s.prompt != null ? t('prompt {0} · cached {1} · produced {2}', fmt(s.prompt), fmt(s.cached), fmt(s.produced)) : undefined}>
      <div className="slot-head"><span className="slot-no">#{s.slot}</span><span className="slot-state">{t(s.state === 'idle' ? 'idle' : s.state === 'prefill' ? 'prefill' : 'decoding')}</span></div>
      {s.state === 'decoding' ? (
        <>
          <div className="slot-big">{fmt(s.produced)}<span className="small muted"> {t('tok')}</span></div>
          <div className="slot-sub small muted">{t('prompt {0}', compact(s.prompt))}{s.cached ? ` · ${t('cached {0}', compact(s.cached))}` : ''}{s.greedy ? <span className="tag" title={t('Greedy sampling: MTP speculative decoding is used')}>MTP</span> : null}</div>
        </>
      ) : s.state === 'prefill' ? (
        <>
          <div className="slot-big">{s.chunksLeft != null ? fmt(s.chunksLeft) : '…'}<span className="small muted"> {t('chunks left')}</span></div>
          <div className="slot-sub small muted">{s.prompt != null ? t('prompt {0}', compact(s.prompt)) : t('reading the prompt')}</div>
        </>
      ) : <div className="slot-big muted">–</div>}
    </div>
  );
}

export function MonitorPanel({ connection, messages, onClose }: { connection: Connection | undefined; messages: Message[]; onClose: () => void }) {
  const { t } = useI18n();
  const [snap, setSnap] = useState<MonitorSnapshot | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [usage, setUsage] = useState<UsageSummary | null>(null);
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    if (!connection) return;
    let alive = true, timer: ReturnType<typeof setTimeout> | null = null;
    // one request at a time, the next one a second after the previous answer: a slow server is never asked twice at once
    const poll = async () => {
      try { const s = await api.monitor(connection.id); if (alive) { setSnap(s); setError(null); } }
      catch (e: any) { if (alive) setError(e.message); }
      if (alive) timer = setTimeout(poll, 1000);
    };
    void poll();
    return () => { alive = false; if (timer) clearTimeout(timer); };
  }, [connection?.id]);
  useEffect(() => { api.usage(7).then(setUsage, () => {}); const tick = setInterval(() => setNow(Date.now()), 1000); return () => clearInterval(tick); }, []);

  const m = snap?.metrics ?? null;
  const hist = snap?.history ?? [];
  const measured = messages.filter(x => x.role === 'assistant' && x.stats && (x.stats.tps != null || x.stats.ttftMs != null));
  const recent = (usage?.recent ?? []).filter(r => !r.error).slice(0, 30).reverse();
  const meanStep = m?.stepMs.length ? m.stepMs.reduce((a, b) => a + b, 0) / m.stepMs.length : null;
  const meanRows = m?.stepRows.length ? m.stepRows.reduce((a, b) => a + b, 0) / m.stepRows.length : null;
  const age = snap ? Math.max(0, Math.round((now - snap.at) / 1000)) : null;
  const notice = !snap ? null
    : snap.reason === 'no-endpoint' ? t('This server has no metrics endpoint (GET {0} answered 404). The panel shows what this app measured.', snap.url)
      : snap.reason ? `${t('No server metrics right now.')} ${snap.message ?? ''}` : null;

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal monitor" onClick={e => e.stopPropagation()}>
        <div className="modal-head">
          <h2>{t('Monitor')}</h2>
          <span className="muted small">{connection?.name}{m?.model ? ` · ${m.model}` : ''}</span>
          <span className="spacer" />
          <span className={`live-chip ${snap?.available ? 'ok' : snap ? 'bad' : ''}`}><span className="dot" /> {snap?.available ? t('live') : snap ? t('no server data') : '…'}{age != null && age > 2 ? ` · ${t('{0}s ago', age)}` : ''}</span>
          <button className="x" onClick={onClose}>×</button>
        </div>
        {!connection ? <p>{t('No connection selected.')}</p> : null}
        {error ? <div className="error-box">{error}</div> : null}
        {notice ? <div className="banner monitor-notice">{notice}</div> : null}

        {m ? (
          <>
            <section className="card">
              <div className="card-head"><h3>{t('Slots')}</h3><span className="spacer" />
                <span className="small"><b className="busy-count">{fmt(m.busy)}</b>/{fmt(m.slots)} {t('busy')} · {t('queue')} <b className="queue-count">{fmt(m.waiting)}</b></span>
              </div>
              <div className="slots">{snap!.slots.map(s => <SlotBox key={s.slot} s={s} />)}</div>
              <div className="slot-legend small muted"><span><i className="sw sw-idle" />{t('idle')}</span><span><i className="sw sw-prefill" />{t('prefill')}</span><span><i className="sw sw-decoding" />{t('decoding (tokens produced)')}</span></div>
            </section>
            <div className="stat-row">
              <div className="stat"><div className="stat-value tok-now">{fmt(m.tokS, 1)}</div><div className="stat-label">{t('tok/s (all slots)')}</div></div>
              <div className="stat"><div className="stat-value">{fmt(meanStep, 1)} ms</div><div className="stat-label">{t('step time (last {0})', m.stepMs.length)}</div></div>
              <div className="stat"><div className="stat-value">{fmt(meanRows, 1)}</div><div className="stat-label">{t('rows per step')}</div></div>
              <div className="stat"><div className="stat-value">{fmt(m.waiting)}</div><div className="stat-label">{t('waiting')}</div></div>
            </div>
            <section className="card">
              <div className="card-head"><h3>{t('Last few minutes')}</h3><span className="spacer" /><span className="muted small">{t('{0} samples, one per second while this panel is open', hist.length)}</span></div>
              <div className="spark-grid">
                <Spark className="spark-tps" label={t('Throughput, all slots')} unit="tok/s" values={hist.map(h => h.tokS)} times={hist.map(h => h.t)} />
                <Spark className="spark-step" label={t('Step time (mean of the last 64 steps)')} unit="ms" values={hist.map(h => h.stepMs)} times={hist.map(h => h.t)} />
                <Spark label={t('Busy slots')} unit="" digits={0} values={hist.map(h => h.busy)} times={hist.map(h => h.t)} />
                <Spark label={t('Last 64 steps (ms each)')} unit="ms" values={m.stepMs} />
              </div>
            </section>
            {m.offload && connection ? <OffloadMonitor connectionId={connection.id} o={m.offload} history={hist} /> : null}
            <section className="card">
              <div className="card-head"><h3>{t('Totals')}</h3></div>
              <div className="totals">
                <div><span className="muted small">{t('Requests')}</span><b>{fmt(m.requestsTotal)}</b></div>
                <div><span className="muted small">{t('Tokens')}</span><b>{fmt(m.tokensTotal)}</b></div>
                <div><span className="muted small">{t('Uptime')}</span><b>{uptime(m.uptimeS)}</b></div>
                <div><span className="muted small">{t('Model')}</span><b>{m.model ?? '–'}</b></div>
                <div><span className="muted small">{t('Answer time')}</span><b>{fmt(snap!.latencyMs)} ms</b></div>
              </div>
            </section>
          </>
        ) : null}

        <section className="card client-metrics">
          <div className="card-head"><h3>{t('Measured in this app')}</h3><span className="spacer" /><span className="muted small">{t('TTFT and tok/s per reply, measured in the page from the stream')}</span></div>
          <div className="spark-grid">
            <Spark label={t('tok/s per reply (last 7 days, all chats)')} unit="tok/s" values={recent.map(r => r.tps)} times={recent.map(r => Date.parse(r.at))} />
            <Spark label={t('TTFT per reply (last 7 days, all chats)')} unit="s" digits={2} values={recent.map(r => (r.ttftMs != null ? r.ttftMs / 1000 : null))} times={recent.map(r => Date.parse(r.at))} />
          </div>
          <div className="stat-row">
            <div className="stat"><div className="stat-value">{usage?.medianTtftMs != null ? `${(usage.medianTtftMs / 1000).toFixed(2)} s` : '–'}</div><div className="stat-label">{t('median TTFT (7 days)')}</div></div>
            <div className="stat"><div className="stat-value">{usage?.medianTps != null ? usage.medianTps.toFixed(1) : '–'}</div><div className="stat-label">{t('median tok/s (7 days)')}</div></div>
            <div className="stat"><div className="stat-value">{usage?.total.replies ?? '–'}</div><div className="stat-label">{t('replies')}</div></div>
          </div>
          {measured.length ? (
            <table className="grid small">
              <thead><tr><th>{t('This chat')}</th><th>TTFT</th><th>tok/s</th><th>{t('prefill tok/s')}</th><th>{t('out')}</th><th>{t('in')}</th></tr></thead>
              <tbody>{measured.slice(-8).reverse().map(x => <tr key={x.id}><td>{x.model}</td><td>{x.stats!.ttftMs != null ? `${(x.stats!.ttftMs / 1000).toFixed(2)} s` : '–'}</td><td>{x.stats!.tps?.toFixed(1) ?? '–'}</td><td>{x.stats!.prefillTps ?? '–'}</td><td>{x.stats!.tokensOut ?? '–'}</td><td>{x.stats!.tokensIn ?? '–'}</td></tr>)}</tbody>
            </table>
          ) : <p className="muted small">{t('No replies measured in this chat yet.')}</p>}
        </section>
      </div>
    </div>
  );
}
