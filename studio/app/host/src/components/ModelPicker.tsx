import { useEffect, useRef, useState } from 'react';
import type { Connection } from '../lib/types';
import type { ModelsState } from '../lib/studio';
import { useI18n } from '../i18n';

interface Props {
  connections: Connection[];
  models: Record<string, ModelsState>;
  connectionId: string;
  model: string;
  onPick: (connectionId: string, model: string) => void;
  onReload: (connectionId: string) => void;
}

/** The chat's model: every saved connection with the models its server lists (GET {base}/models). */
export function ModelPicker({ connections, models, connectionId, model, onPick, onReload }: Props) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const close = (e: MouseEvent) => { if (!ref.current?.contains(e.target as Node)) setOpen(false); };
    window.addEventListener('mousedown', close);
    return () => window.removeEventListener('mousedown', close);
  }, [open]);
  const conn = connections.find(c => c.id === connectionId);
  return (
    <div className="picker" ref={ref}>
      <button className="picker-button" onClick={() => { setOpen(o => !o); if (!open) for (const c of connections) if (!models[c.id]?.models.length) onReload(c.id); }} title={conn ? `${conn.name} · ${conn.baseUrl}` : ''}>
        <span className="picker-model">{model || t('Choose a model')}</span>
        <span className="muted picker-conn">{conn?.name ?? ''}</span>
        <span className="chev">▾</span>
      </button>
      {open && (
        <div className="menu picker-menu">
          {connections.map(c => {
            const st = models[c.id];
            return (
              <div key={c.id} className="menu-group">
                <div className="menu-group-head">
                  <span>{c.name}</span>
                  <span className="muted small">{c.baseUrl}</span>
                  <span className="spacer" />
                  <button className="link small" onClick={() => onReload(c.id)}>{st?.loading ? '…' : t('Reload')}</button>
                </div>
                {st?.error ? <div className="menu-error small">{st.error}</div> : null}
                {st && !st.loading && !st.error && !st.models.length ? <div className="muted small menu-item">{t('No models')}</div> : null}
                {st?.models.map(m => (
                  <button key={m.id} className={`menu-item ${c.id === connectionId && m.id === model ? 'active' : ''}`} onClick={() => { onPick(c.id, m.id); setOpen(false); }}>
                    <span>{m.id}</span>
                    {m.contextMax ? <span className="muted small">{Math.round(m.contextMax / 1024)}K</span> : null}
                  </button>
                ))}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
