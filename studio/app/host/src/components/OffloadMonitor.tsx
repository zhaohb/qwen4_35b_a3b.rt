import { useEffect, useMemo, useRef, useState } from 'react';
import { api } from '../lib/api';
import type { ExpertsSnapshot, MonitorSnapshot, OffloadMetrics } from '../lib/types';
import { useI18n } from '../i18n';
import { Spark } from './MonitorPanel';

/**
 * MoE offload section of the Monitor (q4rt with Q4_OFFLOAD=1): where the routed experts were served from (T0 resident, T1 cache, a
 * prefetched slot, a disk read the step waited for) overall and over the last interval, per layer as stacked bars, and every expert's
 * use count and current tier as a layer x expert heat map. Colors: the four tiers are categorical slots 1-4 in fixed order (--tier-*);
 * in the heat map the hue is the tier (disk = neutral) and the opacity the use count (log scale).
 */
const TIER_KEYS = ['t0', 't1', 'prefetched', 'disk'] as const;
const pct = (n: number | null | undefined, d = 1) => (typeof n === 'number' && Number.isFinite(n) ? `${n.toFixed(d)}%` : '–');
const num = (n: number | null | undefined, d = 0) => (typeof n === 'number' && Number.isFinite(n) ? n.toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d }) : '–');

function useTierNames() {
  const { t } = useI18n();
  return { t0: t('T0 (resident)'), t1: t('T1 cache'), prefetched: t('prefetched'), disk: t('read from disk') } as Record<(typeof TIER_KEYS)[number], string>;
}

/** Per layer: the shares of its expert uses by tier, one stacked column per layer (2px gaps), hover readout, optional table. */
function LayerBars({ uses }: { uses: number[][] }) {
  const { t } = useI18n();
  const names = useTierNames();
  const [hover, setHover] = useState<number | null>(null);
  const [table, setTable] = useState(false);
  const L = uses.length, W = 800, H = 120, gap = 2, bw = (W - gap * (L - 1)) / L;
  const shares = uses.map(u => { const s = u.reduce((a, b) => a + b, 0); return u.map(v => (s ? v / s : 0)); });
  const h = hover !== null ? uses[hover] : null, hs = h ? h.reduce((a, b) => a + b, 0) : 0;
  return (
    <div className="ofl-block">
      <div className="ofl-block-head">
        <span className="muted small">{t('Expert uses per layer, by where the expert was')}</span><span className="spacer" />
        <button className="link small" onClick={() => setTable(v => !v)}>{table ? t('chart') : t('table')}</button>
      </div>
      {table ? (
        <div className="ofl-table-wrap">
          <table className="grid small">
            <thead><tr><th>{t('layer')}</th>{TIER_KEYS.map(k => <th key={k}>{names[k]}</th>)}<th>{t('from disk')}</th></tr></thead>
            <tbody>{uses.map((u, l) => { const s = u.reduce((a, b) => a + b, 0); return <tr key={l}><td>{l}</td>{u.map((v, k) => <td key={k}>{num(v)}</td>)}<td>{pct(s ? (100 * u[3]) / s : null)}</td></tr>; })}</tbody>
          </table>
        </div>
      ) : (
        <div className="ofl-bars" onMouseLeave={() => setHover(null)}
          onMouseMove={e => { const r = e.currentTarget.getBoundingClientRect(); setHover(Math.max(0, Math.min(L - 1, Math.floor(((e.clientX - r.left) / r.width) * L)))); }}>
          <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" role="img" aria-label={t('Expert uses per layer, by where the expert was')}>
            {shares.map((s, l) => {
              let y = H;
              return <g key={l} className={hover === l ? 'ofl-col hot' : 'ofl-col'}>{s.map((v, k) => {
                const hgt = v * H; y -= hgt;
                // 2px surface gap between stacked segments
                return hgt > 0 ? <rect key={k} className={`tier-fill tier-${TIER_KEYS[k]}`} x={l * (bw + gap)} y={y} width={bw} height={Math.max(0, hgt - (y > 0 ? gap : 0))} rx={Math.min(2, bw / 4)} /> : null;
              })}</g>;
            })}
          </svg>
          {h ? <div className="ofl-tip">{t('layer {0}', hover)} · {TIER_KEYS.map((k, i) => `${names[k]} ${pct(hs ? (100 * h[i]) / hs : null)}`).join(' · ')}</div> : null}
        </div>
      )}
      <div className="ofl-axis small muted"><span>{t('layer {0}', 0)}</span><span>{t('layer {0}', L - 1)}</span></div>
    </div>
  );
}

/** layers x experts: hue = tier now (T0 / T1 / disk), opacity = uses since the server started (log scale). Each row in use order (most
 *  used left: the layer's distribution and the tier boundaries show) or in expert-id order. */
function Heatmap({ data }: { data: ExpertsSnapshot }) {
  const { t } = useI18n();
  const names = useTierNames();
  const ref = useRef<HTMLCanvasElement>(null);
  const [hover, setHover] = useState<{ l: number; e: number } | null>(null);
  const [byUse, setByUse] = useState(true);
  const L = data.layers ?? 0, E = data.experts ?? 0;
  const max = useMemo(() => Math.max(1, ...(data.counts ?? []).map(r => Math.max(0, ...r))), [data]);
  // column -> expert id per layer
  const order = useMemo(() => (data.counts ?? []).map(row => {
    const ids = row.map((_, e) => e);
    return byUse ? ids.sort((a, b) => row[b] - row[a] || a - b) : ids;
  }), [data, byUse]);
  useEffect(() => {
    const c = ref.current;
    if (!c || !L || !E) return;
    const cw = 3, ch = 6;  // cell size in canvas pixels (CSS scales the canvas to the card width)
    c.width = E * cw; c.height = L * ch;
    const g = c.getContext('2d')!;
    const css = getComputedStyle(c);
    const color = [css.getPropertyValue('--tier-t0').trim(), css.getPropertyValue('--tier-t1').trim(), css.getPropertyValue('--muted').trim()];
    g.fillStyle = css.getPropertyValue('--panel2').trim(); g.fillRect(0, 0, c.width, c.height);
    for (let l = 0; l < L; l++) for (let col = 0; col < E; col++) {
      const e = order[l][col];
      const n = data.counts![l][e], tier = Math.max(0, Math.min(2, data.tiers![l][e]));
      g.globalAlpha = n > 0 ? 0.18 + 0.82 * (Math.log1p(n) / Math.log1p(max)) : 0.06;
      g.fillStyle = color[tier];
      g.fillRect(col * cw, l * ch, cw, ch - 1);   // 1px row gap
    }
    g.globalAlpha = 1;
  }, [data, L, E, max, order]);
  const cell = hover ? { e: order[hover.l][hover.e], n: data.counts![hover.l][order[hover.l][hover.e]], tier: data.tiers![hover.l][order[hover.l][hover.e]] } : null;
  return (
    <div className="ofl-block">
      <div className="ofl-block-head"><span className="muted small">{t('Every expert: uses since the server started (darker = more) and where it is now')}</span><span className="spacer" />
        <button className="link small" onClick={() => setByUse(v => !v)}>{byUse ? t('order by expert id') : t('order by uses')}</button></div>
      <div className="ofl-heat" onMouseLeave={() => setHover(null)}
        onMouseMove={e => { const r = e.currentTarget.getBoundingClientRect(); setHover({ l: Math.max(0, Math.min(L - 1, Math.floor(((e.clientY - r.top) / r.height) * L))), e: Math.max(0, Math.min(E - 1, Math.floor(((e.clientX - r.left) / r.width) * E))) }); }}>
        <canvas ref={ref} role="img" aria-label={t('Every expert: uses since the server started (darker = more) and where it is now')} />
        {hover && cell ? <div className="ofl-tip">{t('layer {0}', hover.l)} · {t('expert {0}', cell.e)} · {t('uses: {0}', num(cell.n))} · {cell.tier === 0 ? names.t0 : cell.tier === 1 ? names.t1 : t('on disk')}</div> : null}
      </div>
      <div className="ofl-legend small">
        <span><i className="sw tier-t0" />{names.t0}</span><span><i className="sw tier-t1" />{names.t1}</span><span><i className="sw tier-file" />{t('on disk')}</span>
        <span className="muted">{byUse ? t('rows: layers 0-{0}; each row most used first', L - 1) : t('rows: layers 0-{0}; columns: experts 0-{1}', L - 1, E - 1)}</span>
      </div>
    </div>
  );
}

export function OffloadMonitor({ connectionId, o, history }: { connectionId: string; o: OffloadMetrics; history: MonitorSnapshot['history'] }) {
  const { t } = useI18n();
  const names = useTierNames();
  const [experts, setExperts] = useState<ExpertsSnapshot | null>(null);
  useEffect(() => {
    let alive = true, timer: ReturnType<typeof setTimeout> | null = null;
    const poll = async () => {
      try { const d = await api.monitorExperts(connectionId); if (alive) setExperts(d); } catch { /* keep the last */ }
      if (alive) timer = setTimeout(poll, 3000);
    };
    void poll();
    return () => { alive = false; if (timer) clearTimeout(timer); };
  }, [connectionId]);
  const total = TIER_KEYS.reduce((a, k) => a + o.uses[k], 0);
  const share = (k: (typeof TIER_KEYS)[number]) => (total ? (100 * o.uses[k]) / total : null);
  const r = o.recent;
  return (
    <section className="card offload">
      <div className="card-head"><h3>{t('MoE offload')}</h3><span className="spacer" />
        <span className="muted small">{t('T0 {0} experts per layer ({1} GB, {2})', num(o.t0PerLayer), num(o.t0Gb, 2), o.heatRanked ? t('most used first') : t('by id'))} · {t('T1 {0}/{1} slots ({2} GB)', num(o.t1Used), num(o.t1Slots), num(o.t1Gb, 2))} · {t('GPU memory {0} of {1} GB', num(o.allocatedGb, 2), num(o.budgetGb, 2))}</span>
      </div>
      <div className="stat-row">
        {TIER_KEYS.map(k => (
          <div key={k} className={`stat tier-stat tier-${k}`}>
            <div className="stat-value">{pct(r ? r[k] : share(k))}</div>
            <div className="stat-label">{names[k]}{r ? ` · ${t('recent')}` : ''}<br />{t('all: {0}', pct(share(k)))}</div>
          </div>
        ))}
        <div className="stat"><div className="stat-value">{num(r?.stallMsPerS, 0)} {t('ms/s')}</div><div className="stat-label">{t('waiting for reads')}<br />{t('all: {0} s', num(o.stallS, 1))}</div></div>
      </div>
      <div className="spark-grid">
        <Spark label={t('Expert uses read from disk')} unit="%" values={history.map(h => h.diskPct ?? null)} times={history.map(h => h.t)} />
        <Spark label={t('Time waiting for expert reads')} unit={t('ms/s')} digits={0} values={history.map(h => h.stallMsPerS ?? null)} times={history.map(h => h.t)} />
      </div>
      {experts?.available && experts.layerUses ? <LayerBars uses={experts.layerUses} /> : null}
      <div className="ofl-legend small">{TIER_KEYS.map(k => <span key={k}><i className={`sw tier-${k}`} />{names[k]} {pct(share(k))}</span>)}</div>
      {experts?.available ? <Heatmap data={experts} /> : experts ? <p className="muted small">{t('No per-expert data from the server ({0}).', experts.reason ?? '')}</p> : null}
    </section>
  );
}
