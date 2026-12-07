import { useEffect, useRef, useState } from 'react';
import { useStudio } from './lib/studio';
import { api } from './lib/api';
import { I18nProvider, resolveLang, useI18n } from './i18n';
import { Sidebar } from './components/Sidebar';
import { MessageView, attachmentPreview } from './components/MessageView';
import { Composer } from './components/Composer';
import { ModelPicker } from './components/ModelPicker';
import { StatusLine } from './components/StatusLine';
import { EngineInfo } from './components/EngineInfo';
import { SettingsDialog } from './components/settings/SettingsDialog';
import { PreviewPanel, filePreview } from './components/PreviewPanel';
import { UsageDashboard } from './components/UsageDashboard';
import { SkillsPage } from './components/SkillsPage';
import { MonitorPanel } from './components/MonitorPanel';
import type { PreviewRequest } from './components/Markdown';

function Shell() {
  const studio = useStudio();
  const { t } = useI18n();
  const [settingsOpen, setSettingsOpen] = useState<null | 'General' | 'Models' | 'Tools'>(null);
  const [engineOpen, setEngineOpen] = useState(false);
  const [usageOpen, setUsageOpen] = useState(false);
  const [skillsOpen, setSkillsOpen] = useState(false);
  const [monitorOpen, setMonitorOpen] = useState(false);
  const [preview, setPreview] = useState<PreviewRequest | null>(null);
  const [engineOk, setEngineOk] = useState<boolean | null>(null);
  const scroller = useRef<HTMLDivElement>(null);
  const stick = useRef(true);
  const chat = studio.chat;
  const conn = studio.connections.find(c => c.id === chat?.connectionId);
  const busy = studio.isStreaming(chat?.id);
  const agentAvailable = studio.agentStatus ? studio.agentStatus.state !== 'unavailable' : false;

  useEffect(() => { document.documentElement.dataset.theme = studio.settings?.theme ?? 'dark'; }, [studio.settings?.theme]);
  // the engine dot in the header: /health of the chat's connection every 15 s
  useEffect(() => {
    if (!conn) return;
    let alive = true;
    const check = () => api.engine(conn.id).then(i => alive && setEngineOk(i.health.ok), () => alive && setEngineOk(false));
    void check();
    const timer = setInterval(check, 15_000);
    return () => { alive = false; clearInterval(timer); };
  }, [conn?.id]);
  // pick the first model of the connection when the chat has none
  useEffect(() => {
    if (!chat || chat.model) return;
    const first = studio.models[chat.connectionId]?.models[0];
    if (first) void studio.update(chat.id, { model: first.id });
  }, [chat?.id, chat?.model, studio.models]);
  // keep the view at the bottom while streaming unless the person scrolled up
  useEffect(() => { const el = scroller.current; if (el && stick.current) el.scrollTop = el.scrollHeight; });

  if (studio.hostError) return <div className="fatal">{studio.hostError}</div>;
  if (!studio.settings || !chat) return <div className="fatal muted">{t('Loading…')}</div>;
  const lastAssistant = [...chat.messages].reverse().find(m => m.role === 'assistant');

  const onPresent = async (path: string) => { try { setPreview(await filePreview(path)); } catch (e: any) { alert(e.message); } };
  return (
    <div className={`app ${preview ? 'with-preview' : ''}`}>
      <Sidebar
        chats={studio.chatList} currentId={chat.id} streaming={id => studio.isStreaming(id)}
        onOpen={id => void studio.open(id)} onNew={() => studio.create({ mode: studio.settings!.agent.defaultMode, connectionId: chat.connectionId, model: chat.model, thinking: chat.thinking })}
        onDelete={id => void studio.remove(id)} onRename={(id, title) => void studio.update(id, { title })} onPin={(id, pinned) => void studio.update(id, { pinned })}
        footer={<>
          <button className="footer-btn btn-engine" onClick={() => setEngineOpen(true)}><span className={`dot ${engineOk ? 'ok' : engineOk === false ? 'bad' : ''}`} /> {t('Engine')}</button>
          <button className="footer-btn btn-monitor" onClick={() => setMonitorOpen(true)}>{t('Monitor')}</button>
          <button className="footer-btn btn-skills" onClick={() => setSkillsOpen(true)}>{t('Skills')}</button>
          <button className="footer-btn btn-usage" onClick={() => setUsageOpen(true)}>{t('Usage')}</button>
          <button className="footer-btn btn-settings" onClick={() => setSettingsOpen('General')}>{t('Settings')}</button>
        </>}
      />
      <main className="chat">
        <header className="chat-head">
          <ModelPicker connections={studio.connections} models={studio.models} connectionId={chat.connectionId} model={chat.model}
            onPick={(connectionId, model) => void studio.update(chat.id, { connectionId, model })} onReload={id => void studio.loadModels(id)} />
          <span className="chat-head-title" title={chat.title}>{chat.title}</span>
          <span className="spacer" />
          {chat.mode !== 'chat' ? (
            <label className="workspace" title={t('The folder the agent works in')}>
              📁 <input value={chat.workspacePath ?? ''} placeholder={studio.settings.agent.workspace || t('default workspace')} onChange={e => void studio.update(chat.id, { workspacePath: e.target.value })} />
            </label>
          ) : null}
          <button className="icon" title={t('Browser')} onClick={() => setPreview({ kind: 'url', title: t('Browser'), url: '' })}>🌐</button>
          <button className={`engine-pill ${engineOk ? 'ok' : engineOk === false ? 'bad' : ''}`} onClick={() => setEngineOpen(true)}>
            <span className="dot" /> {engineOk ? t('Engine ready') : engineOk === false ? t('Engine offline') : t('Engine')}
          </button>
        </header>
        {chat.mode !== 'chat' && !agentAvailable ? <div className="banner">{t('The agent is not available: {0}', studio.agentStatus?.reason ?? '')} <button className="link" onClick={() => setSettingsOpen('Tools')}>{t('Details')}</button></div> : null}
        <div className="messages" ref={scroller} onScroll={e => { const el = e.currentTarget; stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80; }}>
          {!chat.messages.length ? (
            <div className="empty">
              <h1>Q4RT Studio</h1>
              <p className="muted">{t('Chat with qwen4_35b_a3b.rt, or switch to Agent mode to let it work on this computer.')}</p>
              {engineOk === false ? <p className="warn">{t('The engine at {0} is not answering. Start q4rt serve, or pick another connection.', conn?.baseUrl ?? '')}</p> : null}
            </div>
          ) : chat.messages.map((m, i) => (
            <MessageView key={m.id} message={m} last={i === chat.messages.length - 1}
              onRetry={() => void studio.send(chat.id, null)}
              onDecide={(toolId, d) => studio.approve(chat.id, toolId, d)}
              onPreview={setPreview} onPresent={onPresent}
              onRunPlan={mode => { void studio.update(chat.id, { mode }).then(() => studio.send(chat.id, t('Carry out the plan above, step by step.'))); }} />
          ))}
        </div>
        <Composer busy={busy} mode={chat.mode} thinking={chat.thinking} agentAvailable={agentAvailable} visionOk={conn?.vision !== false}
          onSend={(text, files) => void studio.send(chat.id, text, files)} onStop={() => void studio.stop(chat.id)}
          onMode={mode => void studio.update(chat.id, { mode })} onThinking={thinking => void studio.update(chat.id, { thinking })}
          onPreview={a => setPreview(attachmentPreview(a))} />
        <StatusLine message={lastAssistant} model={chat.model} />
      </main>
      {preview ? <PreviewPanel request={preview} onClose={() => setPreview(null)} /> : null}
      {settingsOpen ? <SettingsDialog studio={studio} initial={settingsOpen} onClose={() => setSettingsOpen(null)} /> : null}
      {engineOpen ? <EngineInfo connection={conn} messages={chat.messages} onClose={() => setEngineOpen(false)} /> : null}
      {usageOpen ? <UsageDashboard onClose={() => setUsageOpen(false)} /> : null}
      {skillsOpen ? <SkillsPage studio={studio} onClose={() => setSkillsOpen(false)} /> : null}
      {monitorOpen ? <MonitorPanel connection={conn} messages={chat.messages} onClose={() => setMonitorOpen(false)} /> : null}
    </div>
  );
}

export function App() {
  const [lang, setLang] = useState(resolveLang(undefined));
  // the language follows the saved setting (read once here; Settings saves it and reloads the provider through this event)
  useEffect(() => {
    const load = () => api.settings().then(s => setLang(resolveLang(s.settings.language))).catch(() => {});
    void load();
    const onChange = () => void load();
    window.addEventListener('q4rt-settings', onChange);
    return () => window.removeEventListener('q4rt-settings', onChange);
  }, []);
  return <I18nProvider lang={lang}><Shell /></I18nProvider>;
}
