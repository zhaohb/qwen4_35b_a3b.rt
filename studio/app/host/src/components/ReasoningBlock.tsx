import { useState } from 'react';
import { useI18n } from '../i18n';

export function ReasoningBlock({ text, live, ms }: { text: string; live: boolean; ms?: number }) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const tokens = Math.max(1, Math.round(text.length / 4));
  const label = live && !ms ? t('Thinking… {0} tokens', tokens) : ms ? t('Thought for {0} s', (ms / 1000).toFixed(1)) : t('Reasoning');
  return (
    <div className={`reasoning ${open ? 'open' : ''} ${live && !ms ? 'live' : ''}`}>
      <button className="reasoning-head" onClick={() => setOpen(o => !o)}>
        <span className="chev">{open ? '▾' : '▸'}</span> {label}
      </button>
      {(open || (live && !ms)) && <div className={`reasoning-body ${open ? '' : 'peek'}`}>{open ? text : text.slice(-400)}</div>}
    </div>
  );
}
