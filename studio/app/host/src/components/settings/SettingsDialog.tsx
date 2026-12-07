import { useEffect, useState } from 'react';
import type { Studio } from '../../lib/studio';
import { api } from '../../lib/api';
import { SettingsModels } from './SettingsModels';
import { SettingsSampling } from './SettingsSampling';
import { SettingsTools } from './SettingsTools';
import { SettingsMcp } from './SettingsMcp';
import { SettingsStorage } from './SettingsStorage';
import { useI18n } from '../../i18n';

const TABS = ['General', 'Models', 'Sampling', 'Tools', 'MCP', 'Storage', 'Updates'] as const;
type Tab = typeof TABS[number];

export function SettingsDialog({ studio, initial = 'General', onClose }: { studio: Studio; initial?: Tab; onClose: () => void }) {
  const { t } = useI18n();
  const [tab, setTab] = useState<Tab>(initial);
  const [version, setVersion] = useState<string>('');
  useEffect(() => { void api.health().then(h => setVersion(h.version)); }, []);
  const s = studio.settings;
  if (!s) return null;
  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal settings" onClick={e => e.stopPropagation()}>
        <div className="modal-head"><h2>{t('Settings')}</h2><span className="spacer" /><button className="x" onClick={onClose}>×</button></div>
        <div className="settings-body">
          <nav className="tabs">{TABS.map(x => <button key={x} className={x === tab ? 'active' : ''} onClick={() => setTab(x)}>{t(x)}</button>)}</nav>
          <section className="tab-body">
            {tab === 'General' && (
              <div className="form-grid">
                <label>{t('Language')}
                  <select value={s.language} onChange={e => studio.saveSettings({ language: e.target.value as any })}>
                    <option value="auto">{t('Automatic')}</option><option value="en">English</option><option value="zh">中文</option>
                  </select>
                </label>
                <label>{t('Theme')}
                  <select value={s.theme} onChange={e => studio.saveSettings({ theme: e.target.value as any })}>
                    <option value="dark">{t('Dark')}</option><option value="light">{t('Light')}</option>
                  </select>
                </label>
                <label>{t('New chats start in')}
                  <select value={s.agent.defaultMode} onChange={e => studio.saveSettings({ agent: { ...s.agent, defaultMode: e.target.value as any } })}>
                    <option value="chat">{t('Chat')}</option><option value="manual">{t('Agent · Manual')}</option><option value="plan">{t('Agent · Plan')}</option><option value="bypass">{t('Agent · Bypass')}</option>
                  </select>
                </label>
              </div>
            )}
            {tab === 'Models' && <SettingsModels connections={studio.connections} catalog={studio.catalog} defaultConnectionId={s.defaultConnectionId}
              onChanged={async () => { const conns = await studio.refreshConnections(); for (const c of conns) void studio.loadModels(c.id); }}
              onDefault={id => studio.saveSettings({ defaultConnectionId: id })} />}
            {tab === 'Sampling' && <SettingsSampling sampling={s.sampling} thinking={s.thinking} onSave={(sampling, thinking) => studio.saveSettings({ sampling, thinking })} />}
            {tab === 'Tools' && <SettingsTools settings={s} groups={studio.toolGroups} agent={studio.agentStatus} onSave={async p => { await studio.saveSettings(p); void studio.refreshAgent(); }} />}
            {tab === 'MCP' && <SettingsMcp servers={s.mcpServers} onSave={mcpServers => studio.saveSettings({ mcpServers })} />}
            {tab === 'Storage' && <SettingsStorage />}
            {tab === 'Updates' && (
              <div>
                <p>Q4RT Studio {version}</p>
                <p className="muted">{t('There is no update feed yet. Install a newer build with its installer; chats and settings are kept in the data folder.')}</p>
                <p className="muted small">{t('Agent: DeepSeek Harness (MIT), pinned version, see THIRD_PARTY.md. Parts of the app are adapted from Strata (MIT).')}</p>
              </div>
            )}
          </section>
        </div>
      </div>
    </div>
  );
}
