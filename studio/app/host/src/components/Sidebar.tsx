import { useMemo, useState } from 'react';
import type { ChatSummary } from '../lib/types';
import { useI18n } from '../i18n';

interface Props {
  chats: ChatSummary[];
  currentId: string | undefined;
  streaming: (id: string) => boolean;
  onOpen: (id: string) => void;
  onNew: () => void;
  onDelete: (id: string) => void;
  onRename: (id: string, title: string) => void;
  onPin: (id: string, pinned: boolean) => void;
  footer: React.ReactNode;
}

function groupOf(c: ChatSummary): string {
  if (c.pinned) return 'Pinned';
  const t = Date.parse(c.updatedAt ?? '') || 0;
  const day = 86400_000;
  const startToday = new Date(); startToday.setHours(0, 0, 0, 0);
  if (t >= startToday.getTime()) return 'Today';
  if (t >= startToday.getTime() - day) return 'Yesterday';
  if (t >= startToday.getTime() - 7 * day) return 'Previous 7 days';
  return 'Older';
}

export function Sidebar({ chats, currentId, streaming, onOpen, onNew, onDelete, onRename, onPin, footer }: Props) {
  const { t } = useI18n();
  const [query, setQuery] = useState('');
  const [editing, setEditing] = useState<string | null>(null);
  const groups = useMemo(() => {
    const q = query.trim().toLowerCase();
    const out = new Map<string, ChatSummary[]>();
    for (const c of chats.filter(c => !q || c.title.toLowerCase().includes(q))) {
      const g = groupOf(c);
      out.set(g, [...(out.get(g) ?? []), c]);
    }
    return ['Pinned', 'Today', 'Yesterday', 'Previous 7 days', 'Older'].filter(g => out.has(g)).map(g => [g, out.get(g)!] as const);
  }, [chats, query]);
  return (
    <aside className="sidebar">
      <div className="brand"><img src="/icon.svg" alt="" width={22} height={22} /> Q4RT Studio</div>
      <button className="new-chat" onClick={onNew}>＋ {t('New chat')}</button>
      <input className="search" placeholder={t('Search chats')} value={query} onChange={e => setQuery(e.target.value)} />
      <nav className="chat-list">
        {groups.map(([g, list]) => (
          <div key={g}>
            <div className="group-label">{t(g)}</div>
            {list.map(c => (
              <div key={c.id} className={`chat-item ${c.id === currentId ? 'active' : ''}`} onClick={() => onOpen(c.id)} onDoubleClick={() => setEditing(c.id)}>
                {streaming(c.id) ? <span className="dot live" /> : c.mode !== 'chat' ? <span className="dot agent" title={t('Agent')} /> : null}
                {editing === c.id ? (
                  <input autoFocus defaultValue={c.title} onClick={e => e.stopPropagation()}
                    onBlur={e => { setEditing(null); if (e.target.value.trim()) onRename(c.id, e.target.value.trim()); }}
                    onKeyDown={e => { if (e.key === 'Enter') (e.target as HTMLInputElement).blur(); if (e.key === 'Escape') setEditing(null); }} />
                ) : <span className="chat-title">{c.title}</span>}
                <span className="chat-buttons">
                  <button title={c.pinned ? t('Unpin') : t('Pin')} onClick={e => { e.stopPropagation(); onPin(c.id, !c.pinned); }}>{c.pinned ? '★' : '☆'}</button>
                  <button title={t('Delete')} onClick={e => { e.stopPropagation(); if (confirm(t('Delete this chat?'))) onDelete(c.id); }}>🗑</button>
                </span>
              </div>
            ))}
          </div>
        ))}
        {!chats.length ? <div className="muted small pad">{t('No chats yet.')}</div> : null}
      </nav>
      <div className="sidebar-footer">{footer}</div>
    </aside>
  );
}
