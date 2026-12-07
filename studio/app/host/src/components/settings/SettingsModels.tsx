import { useState } from 'react';
import { api } from '../../lib/api';
import type { Connection, ModelInfo } from '../../lib/types';
import { useI18n } from '../../i18n';

type Draft = { id?: string; name: string; protocol: Connection['protocol']; baseUrl: string; apiKey: string; reasoningFormat: Connection['reasoningFormat']; vision: boolean; contextMax: string; apiKeySet?: boolean; clearKey?: boolean };
const empty: Draft = { name: '', protocol: 'openai-chat', baseUrl: 'http://127.0.0.1:8011/v1', apiKey: '', reasoningFormat: 'q4rt', vision: true, contextMax: '' };

/** Settings -> Models: saved connections (custom: openai-chat / openai-responses / anthropic, any base URL, optional key). */
export function SettingsModels({ connections, catalog, defaultConnectionId, onChanged, onDefault }: {
  connections: Connection[]; catalog: { id: string; name: string; baseUrl: string; protocol: string; reasoningFormat?: string }[];
  defaultConnectionId: string; onChanged: () => void; onDefault: (id: string) => void;
}) {
  const { t } = useI18n();
  const [draft, setDraft] = useState<Draft | null>(null);
  const [test, setTest] = useState<{ ok: boolean; text: string } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const edit = (c?: Connection) => {
    setTest(null); setError(null);
    setDraft(c ? { id: c.id, name: c.name, protocol: c.protocol, baseUrl: c.baseUrl, apiKey: '', reasoningFormat: c.reasoningFormat, vision: c.vision, contextMax: c.contextMax ? String(c.contextMax) : '', apiKeySet: c.apiKeySet } : { ...empty });
  };
  const save = async () => {
    if (!draft) return;
    try {
      const saved = await api.saveConnection({ ...draft, contextMax: draft.contextMax ? Number(draft.contextMax) : null } as any);
      setDraft(null); onChanged();
      return saved;
    } catch (e: any) { setError(e.message); }
  };
  const runTest = async () => {
    if (!draft) return;
    setTest(null); setError(null);
    try {
      const saved = await api.saveConnection({ ...draft, contextMax: draft.contextMax ? Number(draft.contextMax) : null } as any);
      setDraft(d => (d ? { ...d, id: saved.id, apiKey: '', apiKeySet: saved.apiKeySet } : d));
      onChanged();
      const info = await api.engine(saved.id);
      const models: ModelInfo[] = info.models ?? [];
      setTest({ ok: !!models.length, text: models.length ? t('Found {0} model(s): {1}. Health: {2}', models.length, models.map(m => m.id).join(', '), info.health.ok ? 'OK' : info.health.status || info.health.error) : (info.modelsError ?? t('No models')) });
    } catch (e: any) { setTest({ ok: false, text: e.message }); }
  };
  return (
    <div>
      <p className="muted">{t('Connections to model servers. Our q4rt server speaks the OpenAI chat protocol at http://<host>:8011/v1.')}</p>
      <table className="grid">
        <thead><tr><th>{t('Name')}</th><th>{t('Address')}</th><th>{t('Protocol')}</th><th></th></tr></thead>
        <tbody>
          {connections.map(c => (
            <tr key={c.id}>
              <td>{c.name}{c.id === defaultConnectionId ? <span className="tag">{t('default')}</span> : null}</td>
              <td><code className="small">{c.baseUrl}</code></td>
              <td className="small">{c.protocol}{c.apiKeySet ? ' · 🔑' : ''}</td>
              <td className="right">
                {c.id !== defaultConnectionId ? <button className="link" onClick={() => onDefault(c.id)}>{t('Make default')}</button> : null}
                <button className="link" onClick={() => edit(c)}>{t('Edit')}</button>
                <button className="link danger" onClick={async () => { if (confirm(t('Remove this connection?'))) { await api.deleteConnection(c.id); onChanged(); } }}>{t('Remove')}</button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="row">
        <button onClick={() => edit()}>＋ {t('Add connection')}</button>
        <select value="" onChange={e => { const p = catalog.find(x => x.id === e.target.value); if (p) setDraft({ ...empty, name: p.name, baseUrl: p.baseUrl, protocol: p.protocol as any, reasoningFormat: (p.reasoningFormat as any) ?? 'effort' }); }}>
          <option value="">{t('From a preset…')}</option>
          {catalog.map(p => <option key={p.id} value={p.id}>{p.name}</option>)}
        </select>
      </div>
      {draft && (
        <div className="editor">
          <h3>{draft.id ? t('Edit connection') : t('New connection')}</h3>
          <label>{t('Name')}<input value={draft.name} onChange={e => setDraft({ ...draft, name: e.target.value })} placeholder="Q4RT (local)" /></label>
          <label>{t('Base URL')}<input value={draft.baseUrl} onChange={e => setDraft({ ...draft, baseUrl: e.target.value })} placeholder="http://127.0.0.1:8011/v1" /></label>
          <label>{t('Protocol')}
            <select value={draft.protocol} onChange={e => setDraft({ ...draft, protocol: e.target.value as any })}>
              <option value="openai-chat">OpenAI Chat Completions</option>
              <option value="openai-responses">OpenAI Responses</option>
              <option value="anthropic">Anthropic Messages</option>
            </select>
          </label>
          <label>{t('API key (optional)')}<input type="password" value={draft.apiKey} onChange={e => setDraft({ ...draft, apiKey: e.target.value })} placeholder={draft.apiKeySet ? t('saved - leave empty to keep') : ''} /></label>
          {draft.apiKeySet ? <label className="check"><input type="checkbox" checked={!!draft.clearKey} onChange={e => setDraft({ ...draft, clearKey: e.target.checked })} /> {t('Remove the saved key')}</label> : null}
          <label>{t('Reasoning format')}
            <select value={draft.reasoningFormat} onChange={e => setDraft({ ...draft, reasoningFormat: e.target.value as any })}>
              <option value="q4rt">{t('q4rt: reasoning_effort + chat_template_kwargs.enable_thinking')}</option>
              <option value="effort">{t('reasoning_effort only')}</option>
              <option value="none">{t('Provider default (send nothing)')}</option>
            </select>
          </label>
          <label>{t('Context window (optional, else from /models)')}<input value={draft.contextMax} onChange={e => setDraft({ ...draft, contextMax: e.target.value.replace(/\D/g, '') })} placeholder="32768" /></label>
          <label className="check"><input type="checkbox" checked={draft.vision} onChange={e => setDraft({ ...draft, vision: e.target.checked })} /> {t('Read pictures with this connection')}</label>
          {error ? <div className="error-box">{error}</div> : null}
          {test ? <div className={test.ok ? 'ok-box' : 'error-box'}>{test.text}</div> : null}
          <div className="row">
            <button className="primary" onClick={save}>{t('Save')}</button>
            <button onClick={runTest}>{t('Save and test')}</button>
            <button onClick={() => setDraft(null)}>{t('Cancel')}</button>
          </div>
        </div>
      )}
    </div>
  );
}
