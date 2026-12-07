import { useState } from 'react';
import type { AgentStatus, Settings, ToolGroup } from '../../lib/types';
import { useI18n } from '../../i18n';

/** Settings -> Tools: the agent's tool groups (Strata's tools-catalog), web without asking, blocked folders, the agent's workspace. */
export function SettingsTools({ settings, groups, agent, onSave }: { settings: Settings; groups: ToolGroup[]; agent: AgentStatus | null; onSave: (patch: Partial<Settings>) => Promise<unknown> }) {
  const { t } = useI18n();
  const [off, setOff] = useState<string[]>(settings.tools.off);
  const [web, setWeb] = useState(settings.tools.webWithoutAsking);
  const [blocked, setBlocked] = useState(settings.tools.blockedFolders.join('\n'));
  const [workspace, setWorkspace] = useState(settings.agent.workspace);
  const [saved, setSaved] = useState(false);
  const areas = [...new Set(groups.map(g => g.area))];
  const AREA: Record<string, string> = { computer: 'On this computer', web: 'On the web', together: 'Working together' };
  return (
    <div>
      <div className={`agent-state ${agent?.state ?? ''}`}>
        <b>{t('Agent')}:</b> {agent ? t(agent.state === 'unavailable' ? 'Not available' : agent.state === 'ready' ? 'Running' : agent.state === 'starting' ? 'Starting' : agent.state === 'error' ? 'Error' : 'Ready to start') : '…'}
        {agent?.harness?.version ? <span className="muted"> · DeepSeek Harness {agent.harness.version}</span> : null}
        {agent?.reason ? <div className="muted small">{agent.reason}</div> : null}
        {agent?.detail ? <details><summary className="small">{t('Details')}</summary><pre className="small">{agent.detail}</pre></details> : null}
      </div>
      <label className="block">{t('Agent workspace folder (where the agent works; empty = a folder per chat in the data folder)')}
        <input value={workspace} onChange={e => setWorkspace(e.target.value)} placeholder={/Windows/i.test(navigator.userAgent) ? 'C:\\Users\\me\\projects\\demo' : '/home/me/projects/demo'} />
      </label>
      {areas.map(a => (
        <div key={a} className="tool-area">
          <h4>{t(AREA[a] ?? a)}</h4>
          {groups.filter(g => g.area === a).map(g => (
            <label key={g.id} className="check tool-group">
              <input type="checkbox" checked={!off.includes(g.id)} onChange={e => setOff(o => (e.target.checked ? o.filter(x => x !== g.id) : [...o, g.id]))} />
              <span><b>{t(g.name)}</b>{g.asks ? <span className="tag">{t('asks in Manual')}</span> : null}<br /><span className="muted small">{t(g.about)}</span></span>
            </label>
          ))}
        </div>
      ))}
      <label className="block">{t('Blocked folders (one per line): the agent may never touch them, in any mode')}
        <textarea rows={3} value={blocked} onChange={e => setBlocked(e.target.value)} />
      </label>
      <div className="row">
        <button className="primary" onClick={async () => {
          await onSave({ tools: { off, webWithoutAsking: web, blockedFolders: blocked.split('\n').map(s => s.trim()).filter(Boolean) }, agent: { ...settings.agent, workspace: workspace.trim() } });
          setSaved(true); setTimeout(() => setSaved(false), 1500);
        }}>{t('Save')}</button>
        {saved ? <span className="ok">{t('Saved. The agent restarts with the new tools at the next message.')}</span> : null}
      </div>
    </div>
  );
}
