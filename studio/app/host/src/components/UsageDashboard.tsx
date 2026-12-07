import { useEffect, useState } from 'react';
import { api } from '../lib/api';
import type { UsageSummary } from '../lib/types';
import { useI18n } from '../i18n';

const fmt = (n: number) => (n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e4 ? `${(n / 1e3).toFixed(1)}k` : String(n));

/** One series per day: single hue, rounded data-ends on the baseline, 2px gaps, hover tooltip, table view beside it. */
function DayBars({ rows, metric }: { rows: UsageSummary['byDay']; metric: 'tokensOut' | 'replies' }) {
  const { t } = useI18n();
  const [hover, setHover] = useState<number | null>(null);
  const W = 640, H = 160, pad = { l: 36, r: 8, t: 8, b: 20 };
  const values = rows.map(r => r[metric]);
  const max = Math.max(1, ...values);
  const slot = (W - pad.l - pad.r) / rows.length;
  const bw = Math.max(2, slot - 2);
  const y = (v: number) => pad.t + (H - pad.t - pad.b) * (1 - v / max);
  const ticks = [0, max / 2, max];
  return (
    <div className="chart" onMouseLeave={() => setHover(null)}>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label={metric === 'tokensOut' ? t('Output tokens per day') : t('Replies per day')}>
        {ticks.map(v => (
          <g key={v}>
            <line x1={pad.l} x2={W - pad.r} y1={y(v)} y2={y(v)} className="grid-line" />
            <text x={pad.l - 4} y={y(v) + 3} textAnchor="end" className="axis-text">{fmt(Math.round(v))}</text>
          </g>
        ))}
        {rows.map((r, i) => {
          const v = r[metric];
          const x = pad.l + i * slot + 1;
          const top = y(v), base = y(0);
          const h = Math.max(0, base - top);
          const rad = Math.min(4, h, bw / 2);
          return (
            <g key={r.day} onMouseEnter={() => setHover(i)}>
              <rect x={pad.l + i * slot} y={pad.t} width={slot} height={H - pad.t - pad.b} fill="transparent" />
              {h > 0 ? <path className="bar" d={`M${x},${base} V${top + rad} Q${x},${top} ${x + rad},${top} H${x + bw - rad} Q${x + bw},${top} ${x + bw},${top + rad} V${base} Z`} opacity={hover === null || hover === i ? 1 : 0.55} /> : null}
              {i % Math.ceil(rows.length / 8) === 0 ? <text x={x + bw / 2} y={H - 6} textAnchor="middle" className="axis-text">{r.day.slice(5)}</text> : null}
            </g>
          );
        })}
      </svg>
      {hover !== null ? (
        <div className="tooltip" style={{ left: `${((pad.l + hover * slot + slot / 2) / W) * 100}%` }}>
          <b>{rows[hover].day}</b><br />{t('{0} replies', rows[hover].replies)} · {t('{0} out', fmt(rows[hover].tokensOut))} · {t('{0} in', fmt(rows[hover].tokensIn))}
        </div>
      ) : null}
    </div>
  );
}

export function UsageDashboard({ onClose }: { onClose: () => void }) {
  const { t } = useI18n();
  const [days, setDays] = useState(30);
  const [metric, setMetric] = useState<'tokensOut' | 'replies'>('tokensOut');
  const [data, setData] = useState<UsageSummary | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { api.usage(days).then(setData, e => setError(e.message)); }, [days]);
  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal usage" onClick={e => e.stopPropagation()}>
        <div className="modal-head">
          <h2>{t('Usage')}</h2><span className="spacer" />
          <select value={days} onChange={e => setDays(Number(e.target.value))}>
            <option value={7}>{t('Last 7 days')}</option><option value={30}>{t('Last 30 days')}</option><option value={90}>{t('Last 90 days')}</option>
          </select>
          <button className="x" onClick={onClose}>×</button>
        </div>
        {error ? <div className="error-box">{error}</div> : null}
        {!data ? <p>…</p> : (
          <>
            <div className="stat-row">
              <div className="stat"><div className="stat-value">{data.total.replies}</div><div className="stat-label">{t('replies')}</div></div>
              <div className="stat"><div className="stat-value">{fmt(data.total.tokensOut)}</div><div className="stat-label">{t('output tokens')}</div></div>
              <div className="stat"><div className="stat-value">{fmt(data.total.tokensIn)}</div><div className="stat-label">{t('prompt tokens')}</div></div>
              <div className="stat"><div className="stat-value">{data.medianTtftMs != null ? `${(data.medianTtftMs / 1000).toFixed(2)} s` : '–'}</div><div className="stat-label">{t('median TTFT')}</div></div>
              <div className="stat"><div className="stat-value">{data.medianTps != null ? data.medianTps.toFixed(1) : '–'}</div><div className="stat-label">{t('median tok/s')}</div></div>
              <div className="stat"><div className="stat-value">{data.total.agentTurns}</div><div className="stat-label">{t('agent turns')}</div></div>
            </div>
            <div className="row">
              <h3>{metric === 'tokensOut' ? t('Output tokens per day') : t('Replies per day')}</h3>
              <span className="spacer" />
              <select value={metric} onChange={e => setMetric(e.target.value as any)}>
                <option value="tokensOut">{t('Output tokens')}</option><option value="replies">{t('Replies')}</option>
              </select>
            </div>
            <DayBars rows={data.byDay} metric={metric} />
            <h3>{t('By model')}</h3>
            <table className="grid">
              <thead><tr><th>{t('Model')}</th><th>{t('replies')}</th><th>{t('out')}</th><th>{t('in')}</th><th>{t('avg tok/s')}</th><th>{t('avg TTFT')}</th></tr></thead>
              <tbody>{data.byModel.map(m => <tr key={m.model}><td>{m.model}</td><td>{m.replies}</td><td>{fmt(m.tokensOut)}</td><td>{fmt(m.tokensIn)}</td><td>{m.avgTps ?? '–'}</td><td>{m.avgTtftMs != null ? `${(m.avgTtftMs / 1000).toFixed(2)} s` : '–'}</td></tr>)}</tbody>
            </table>
            <details>
              <summary>{t('Recent replies (table)')}</summary>
              <table className="grid small">
                <thead><tr><th>{t('Time')}</th><th>{t('Model')}</th><th>{t('Agent')}</th><th>{t('out')}</th><th>{t('in')}</th><th>TTFT</th><th>tok/s</th><th>{t('Error')}</th></tr></thead>
                <tbody>{data.recent.map((r, i) => <tr key={i}><td>{new Date(r.at).toLocaleString()}</td><td>{r.model}</td><td>{r.agent ? '✓' : ''}</td><td>{r.tokensOut ?? '–'}</td><td>{r.tokensIn ?? '–'}</td><td>{r.ttftMs != null ? (r.ttftMs / 1000).toFixed(2) : '–'}</td><td>{r.tps ?? '–'}</td><td>{r.error ?? ''}</td></tr>)}</tbody>
              </table>
            </details>
          </>
        )}
      </div>
    </div>
  );
}
