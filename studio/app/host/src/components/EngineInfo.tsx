import { useEffect, useState } from 'react';
import { api } from '../lib/api';
import type { Connection, EngineInfo as Info, Message } from '../lib/types';
import { useI18n } from '../i18n';

/** Engine panel: the server's /health and /v1/models, plus what this window measured from recent replies. */
export function EngineInfo({ connection, messages, onClose }: { connection: Connection | undefined; messages: Message[]; onClose: () => void }) {
  const { t } = useI18n();
  const [info, setInfo] = useState<Info | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (!connection) return;
    let alive = true;
    const load = () => api.engine(connection.id).then(i => { if (alive) { setInfo(i); setError(null); } }, e => alive && setError(e.message));
    void load();
    const timer = setInterval(load, 5000);
    return () => { alive = false; clearInterval(timer); };
  }, [connection?.id]);
  const measured = messages.filter(m => m.role === 'assistant' && m.stats && (m.stats.tps != null || m.stats.ttftMs != null)).slice(-10).reverse();
  const h = info?.health;
  const state = !h ? '…' : h.ok ? t('Ready') : h.loading ? t('Loading the model (HTTP 503)') : h.status ? t('Unhealthy (HTTP {0})', h.status) : t('Not reachable ({0})', h.error ?? '?');
  const avg = (xs: number[]) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null);
  const avgTps = avg(measured.map(m => m.stats!.tps!).filter(x => x != null));
  const avgTtft = avg(measured.map(m => m.stats!.ttftMs!).filter(x => x != null));
  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal engine" onClick={e => e.stopPropagation()}>
        <div className="modal-head"><h2>{t('Engine')}</h2><span className="spacer" /><button className="x" onClick={onClose}>×</button></div>
        {!connection ? <p>{t('No connection selected.')}</p> : (
          <>
            <table className="kv">
              <tbody>
                <tr><th>{t('Connection')}</th><td>{connection.name}</td></tr>
                <tr><th>{t('Address')}</th><td><code>{connection.baseUrl}</code></td></tr>
                <tr><th>{t('Health')}</th><td><span className={`dot ${h?.ok ? 'ok' : h?.loading ? 'warn' : 'bad'}`} /> {state}{h ? <span className="muted"> · {h.latencyMs} ms</span> : null}</td></tr>
                {h?.body && typeof h.body === 'object' ? <tr><th>/health</th><td><code className="small">{JSON.stringify(h.body)}</code></td></tr> : null}
                <tr><th>{t('Models')}</th><td>{info?.models?.length ? info.models.map(m => <div key={m.id}><code>{m.id}</code>{m.contextMax ? <span className="muted"> · {t('context {0}', m.contextMax)}</span> : null}</div>) : <span className="muted">{info?.modelsError ?? '…'}</span>}</td></tr>
                <tr><th>{t('Checked')}</th><td className="muted">{info ? new Date(info.checkedAt).toLocaleTimeString() : '…'}</td></tr>
              </tbody>
            </table>
            {error ? <div className="error-box">{error}</div> : null}
            <h3>{t('Measured in this chat')}</h3>
            <p className="muted small">{t('TTFT and tok/s are measured in this window from the streamed reply (first token time, and output tokens over the streaming time).')}</p>
            {measured.length ? (
              <>
                <div className="stat-row">
                  <div className="stat"><div className="stat-value">{avgTtft != null ? `${(avgTtft / 1000).toFixed(2)} s` : '–'}</div><div className="stat-label">{t('avg TTFT')}</div></div>
                  <div className="stat"><div className="stat-value">{avgTps != null ? avgTps.toFixed(1) : '–'}</div><div className="stat-label">{t('avg tok/s')}</div></div>
                  <div className="stat"><div className="stat-value">{measured.length}</div><div className="stat-label">{t('replies')}</div></div>
                </div>
                <table className="grid small">
                  <thead><tr><th>{t('Model')}</th><th>TTFT</th><th>tok/s</th><th>{t('prefill tok/s')}</th><th>{t('out')}</th><th>{t('in')}</th></tr></thead>
                  <tbody>{measured.map(m => <tr key={m.id}><td>{m.model}</td><td>{m.stats!.ttftMs != null ? (m.stats!.ttftMs / 1000).toFixed(2) : '–'}</td><td>{m.stats!.tps?.toFixed(1) ?? '–'}</td><td>{m.stats!.prefillTps ?? '–'}</td><td>{m.stats!.tokensOut ?? '–'}</td><td>{m.stats!.tokensIn ?? '–'}</td></tr>)}</tbody>
                </table>
              </>
            ) : <p className="muted">{t('No replies measured yet.')}</p>}
          </>
        )}
      </div>
    </div>
  );
}
