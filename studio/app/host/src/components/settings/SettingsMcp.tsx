import { useState } from 'react';
import type { McpServer } from '../../lib/types';
import { useI18n } from '../../i18n';

const EXAMPLE = `{
  "playwright": { "command": "npx", "args": ["-y", "@playwright/mcp@latest", "--isolated"] },
  "docs": { "url": "http://127.0.0.1:9000/mcp", "headers": { "Authorization": "Bearer ..." }, "disabled": true }
}`;
const NAME = /^[A-Za-z0-9_-]{1,32}$/;

/** Settings -> MCP: tool servers for the agent (stdio command or streamable-HTTP URL), as a JSON object like other MCP clients use. */
export function SettingsMcp({ servers, onSave }: { servers: Record<string, McpServer>; onSave: (s: Record<string, McpServer>) => Promise<unknown> }) {
  const { t } = useI18n();
  const [text, setText] = useState(JSON.stringify(servers ?? {}, null, 2));
  const [error, setError] = useState<string | null>(null);
  const [saved, setSaved] = useState(false);
  let parsed: Record<string, McpServer> | null = null;
  try { parsed = JSON.parse(text || '{}'); } catch { parsed = null; }
  const save = async () => {
    setError(null);
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return setError(t('Not a JSON object.'));
    for (const [name, s] of Object.entries(parsed)) {
      if (!NAME.test(name)) return setError(t('Server name "{0}": up to 32 letters, numbers, - or _.', name));
      if (!s || (!s.command && !s.url)) return setError(t('Server "{0}" needs a "command" or a "url".', name));
    }
    await onSave(parsed);
    setSaved(true); setTimeout(() => setSaved(false), 1500);
  };
  return (
    <div>
      <p className="muted">{t('Tool servers (MCP) the agent can use. Their tools appear as mcp__<name>__<tool>. In Manual mode every call asks first; in Plan mode they are refused.')}</p>
      <textarea className="code-input" rows={14} spellCheck={false} value={text} onChange={e => setText(e.target.value)} />
      {!parsed ? <div className="error-box small">{t('Not valid JSON yet.')}</div> : (
        <ul className="small">{Object.entries(parsed).map(([n, s]) => <li key={n}><code>{n}</code>: {s.disabled ? t('off') : s.command ? `${s.command} ${(s.args ?? []).join(' ')}` : s.url}</li>)}</ul>
      )}
      {error ? <div className="error-box">{error}</div> : null}
      <div className="row">
        <button className="primary" onClick={save}>{t('Save')}</button>
        <button onClick={() => setText(EXAMPLE)}>{t('Insert example')}</button>
        {saved ? <span className="ok">{t('Saved. The agent restarts with the new tools at the next message.')}</span> : null}
      </div>
    </div>
  );
}
