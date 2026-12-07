import { useState } from 'react';
import type { ToolCard as Card } from '../lib/types';
import { useI18n } from '../i18n';

const ICON: Record<Card['state'], string> = { running: '◌', proposed: '?', done: '✓', denied: '⊘', error: '✕' };

/** One tool call of the agent: what it does, its state, and Approve/Deny while it waits (Manual mode). */
export function ToolCard({ card, onDecide, onPresent }: { card: Card; onDecide?: (decision: 'approve' | 'deny') => Promise<void> | void; onPresent?: (path: string) => void }) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  if (card.superseded) return null;
  const args = (card.args ?? {}) as Record<string, any>;
  const todos = card.name === 'todo_write' && Array.isArray(args.todos) ? (args.todos as { content?: string; status?: string }[]) : null;
  const presentPath = card.name === 'present' ? String(args.file_path ?? args.path ?? '') : '';
  const decide = async (d: 'approve' | 'deny') => { setBusy(true); try { await onDecide?.(d); } finally { setBusy(false); } };
  return (
    <div className={`toolcard state-${card.state} scope-${card.scope ?? 'connected'}`}>
      <button className="toolcard-head" onClick={() => setOpen(o => !o)}>
        <span className={`tool-icon ${card.state === 'running' ? 'spin' : ''}`}>{ICON[card.state]}</span>
        <span className="tool-verb">{t(card.verb ?? card.name)}</span>
        {card.target ? <span className="tool-target" title={card.target}>{card.target}</span> : null}
        <span className="spacer" />
        {card.approved && card.state !== 'proposed' ? <span className="tool-badge">{t('Approved')}</span> : null}
        {card.durationMs != null ? <span className="tool-time">{(card.durationMs / 1000).toFixed(1)} s</span> : null}
      </button>
      {card.state === 'proposed' && (
        <div className="approval">
          <div className="approval-text">{card.effect ?? t('Needs your approval.')}</div>
          {card.preview ? <pre className="tool-preview">{card.preview}</pre> : null}
          <div className="approval-buttons">
            <button className="primary" disabled={busy} onClick={() => decide('approve')}>{t('Approve')}</button>
            <button disabled={busy} onClick={() => decide('deny')}>{t('Deny')}</button>
          </div>
        </div>
      )}
      {todos && (
        <ul className="todos">
          {todos.map((td, i) => (
            <li key={i} className={`todo-${td.status ?? 'pending'}`}>{td.status === 'completed' ? '☑' : td.status === 'in_progress' ? '◐' : '☐'} {td.content}</li>
          ))}
        </ul>
      )}
      {presentPath && onPresent && card.state === 'done' ? <button className="link" onClick={() => onPresent(presentPath)}>{t('Open in preview')}</button> : null}
      {open && card.state !== 'proposed' && (
        <div className="toolcard-body">
          {card.effect ? <div className="tool-effect">{card.effect}</div> : null}
          {card.preview ? <pre className="tool-preview">{card.preview}</pre> : null}
          {card.result ? <pre className="tool-result">{card.result}</pre> : null}
        </div>
      )}
    </div>
  );
}
