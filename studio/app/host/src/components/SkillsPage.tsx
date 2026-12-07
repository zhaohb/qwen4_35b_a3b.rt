import { useEffect, useState } from 'react';
import { api } from '../lib/api';
import type { Skill, SkillDetail, SkillsList, SkillSource } from '../lib/types';
import type { Studio } from '../lib/studio';
import { useI18n } from '../i18n';

/**
 * The Skills page, built like Strata's (src/screens/Skills.tsx): quiet rows with a switch, all editing in one focused dialog.
 * Lists every skill the agent sees (built-in, written here, shared ~/.agents/skills), shows a skill's SKILL.md, and creates / edits / deletes
 * the skills written here. The host writes the list into the folder the agent watches, so a change is there for the agent's next step.
 */
const GROUPS: { source: SkillSource; title: string; about: string }[] = [
  { source: 'user', title: 'Your skills', about: 'Written in this app. Saved in {0}.' },
  { source: 'shared', title: 'Shared skills', about: 'From {0} (read-only here; switch them on or off).' },
  { source: 'bundled', title: 'Built-in skills', about: 'Shipped with Q4RT Studio (read-only; switch them on or off).' },
];

/** The kebab-case name the host will give the skill (server/skill-files.mjs skillSlug). */
const slugOf = (name: string) => name.toLowerCase().normalize('NFKD').replace(/[̀-ͯ]/g, '').replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 60);

type Draft ={ id: string | null; name: string; description: string; body: string; enabled: boolean };

export function SkillsPage({ studio, onClose }: { studio: Studio; onClose: () => void }) {
  const { t } = useI18n();
  const [data, setData] = useState<SkillsList | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [query, setQuery] = useState('');
  const [busy, setBusy] = useState<string | null>(null);
  const [viewing, setViewing] = useState<SkillDetail | null>(null);
  const [draft, setDraft] = useState<Draft | null>(null);
  const [draftError, setDraftError] = useState<string | null>(null);
  const [confirm, setConfirm] = useState<Skill | null>(null);
  const toolOff = studio.settings?.tools.off.includes('skills') ?? false;

  const load = () => api.skills().then(d => { setData(d); setError(null); }, e => setError(e.message));
  useEffect(() => { void load(); }, []);

  async function act(key: string, fn: () => Promise<unknown>) {
    setBusy(key); setError(null);
    try { await fn(); await load(); } catch (e: any) { setError(e.message); } finally { setBusy(null); }
  }
  const seen = new Map((data?.agentSeen ?? []).map(s => [s.name, s]));
  const q = query.trim().toLowerCase();
  // skills the running agent lists that are not in the app's folder (a Harness plugin brings its own, e.g. the Windows sandbox one)
  const ours = new Set((data?.skills ?? []).map(s => s.agentName));
  const pluginSkills = (data?.agentSeen ?? []).filter(s => !ours.has(s.name) && (!q || `${s.name} ${s.description}`.toLowerCase().includes(q)));
  const visible = (data?.skills ?? []).filter(s => !q || `${s.name} ${s.slug} ${s.description}`.toLowerCase().includes(q));
  const open = async (s: Skill) => { try { setViewing(await api.skill(s.id)); } catch (e: any) { setError(e.message); } };
  const edit = async (s: Skill) => {
    try { const d = await api.skill(s.id); setDraft({ id: d.id, name: d.name, description: d.description, body: d.body, enabled: d.enabled }); setDraftError(null); setViewing(null); }
    catch (e: any) { setError(e.message); }
  };
  async function save() {
    if (!draft) return;
    setBusy('save'); setDraftError(null);
    try {
      if (draft.id) await api.updateSkill(draft.id, { name: draft.name, description: draft.description, body: draft.body, enabled: draft.enabled });
      else await api.createSkill({ name: draft.name, description: draft.description, body: draft.body, enabled: draft.enabled });
      setDraft(null); await load();
    } catch (e: any) { setDraftError(e.message); } finally { setBusy(null); }
  }

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal skills-page" onClick={e => e.stopPropagation()}>
        <div className="modal-head">
          <h2>{t('Skills')}</h2>
          <span className="muted small">{t('Instructions the agent loads when a task fits them')}</span>
          <span className="spacer" />
          <input type="search" className="skills-search" placeholder={t('Search skills…')} value={query} onChange={e => setQuery(e.target.value)} />
          <button className="icon" title={t('Refresh')} disabled={!!busy} onClick={() => void act('refresh', async () => {})}>⟳</button>
          <button className="primary new-skill" disabled={!!busy} onClick={() => { setDraft({ id: null, name: '', description: '', body: '', enabled: true }); setDraftError(null); }}>{t('New skill')}</button>
          <button className="x" onClick={onClose}>×</button>
        </div>
        {toolOff ? (
          <div className="banner skills-off">{t('The Skills tool is switched off in Settings → Tools, so the agent does not use these skills.')}{' '}
            <button className="link" onClick={() => void act('tool', () => studio.saveSettings({ tools: { ...studio.settings!.tools, off: studio.settings!.tools.off.filter(x => x !== 'skills') } }))}>{t('Turn it on')}</button>
          </div>
        ) : null}
        <p className="muted small skills-agent">
          {data?.agentSeen ? t('The running agent sees {0} skill(s).', data.agentSeen.length) : t('The agent is not running now; the list below is what it will see at its next message.')}
          {data ? <> {t('Agent folder:')} <code>{data.dirs.live}</code></> : null}
        </p>
        {error ? <div className="error-box">{error}</div> : null}
        {!data ? <p>…</p> : GROUPS.map(g => {
          const rows = visible.filter(s => s.source === g.source);
          if (!rows.length && g.source !== 'user') return null;
          return (
            <section key={g.source} className="skill-group" data-source={g.source}>
              <h3>{t(g.title)} <span className="muted small">{rows.length}</span></h3>
              <p className="muted small">{t(g.about, g.source === 'user' ? data.dirs.user : data.dirs.shared)}</p>
              {!rows.length ? <p className="muted">{q ? t('No matching skills.') : t('No skills yet. Write one with "New skill".')}</p> : rows.map(s => {
                const agentSees = s.agentName ? seen.get(s.agentName) : undefined;
                return (
                  <article key={s.id} className={`skill-row ${s.enabled ? '' : 'off'}`} data-id={s.id}>
                    <span className="skill-symbol" aria-hidden="true">✦</span>
                    <div className="skill-copy">
                      <div className="skill-title">
                        <b>{s.name}</b>
                        {s.agentName ? <code className="small">/{s.agentName}</code> : null}
                        {!s.enabled ? <span className="tag">{t('off')}</span> : null}
                        {agentSees ? (agentSees.modelInvocable
                          ? <span className="tag ok-tag" title={t('Listed by the running agent')}>✓ {t('agent sees it')}</span>
                          : <span className="tag" title={t('Listed by the running agent')}>{t('agent has it, not offered to the model')}</span>) : null}
                        {s.problem ? <span className="tag warn-tag">{t(s.problem === 'empty' ? 'no instructions' : 'no valid name')}</span> : null}
                      </div>
                      <div className="small">{s.description || <span className="muted">{t('No description.')}</span>}</div>
                      <div className="muted small skill-path" title={s.path}>{s.path}</div>
                    </div>
                    <div className="skill-actions">
                      <button className="link view-skill" onClick={() => void open(s)}>{t('View')}</button>
                      {s.editable ? <button className="link edit-skill" disabled={!!busy} onClick={() => void edit(s)}>{t('Edit')}</button> : null}
                      {s.editable ? <button className="link danger delete-skill" disabled={!!busy} onClick={() => setConfirm(s)}>{t('Delete')}</button> : null}
                      <button className="switch" role="switch" aria-checked={s.enabled} aria-label={t('Enable {0}', s.name)} disabled={!!busy}
                        onClick={() => void act(s.id, () => api.updateSkill(s.id, { enabled: !s.enabled }))}><i /></button>
                    </div>
                  </article>
                );
              })}
            </section>
          );
        })}
        {pluginSkills.length ? (
          <section className="skill-group" data-source="agent">
            <h3>{t('Provided by the agent')} <span className="muted small">{pluginSkills.length}</span></h3>
            <p className="muted small">{t('These come with DeepSeek Harness plugins, not from a skills folder; they cannot be changed or switched off here.')}</p>
            {pluginSkills.map(s => (
              <article key={s.name} className="skill-row" data-id={`agent:${s.name}`}>
                <span className="skill-symbol" aria-hidden="true">✦</span>
                <div className="skill-copy">
                  <div className="skill-title"><b>{s.name}</b><code className="small">/{s.name}</code><span className="tag ok-tag">✓ {t('agent sees it')}</span></div>
                  <div className="small">{s.description || <span className="muted">{t('No description.')}</span>}</div>
                  {s.path ? <div className="muted small skill-path" title={s.path}>{s.path}</div> : null}
                </div>
              </article>
            ))}
          </section>
        ) : null}
      </div>

      {viewing ? (
        <div className="modal-backdrop inner" onClick={e => { e.stopPropagation(); setViewing(null); }}>
          <div className="modal skill-view" onClick={e => e.stopPropagation()}>
            <div className="modal-head"><h2>{viewing.name}</h2><span className="tag">{t(viewing.source === 'user' ? 'yours' : viewing.source === 'shared' ? 'shared' : 'built-in')}</span><span className="spacer" />
              {viewing.editable ? <button onClick={() => void edit(viewing)}>{t('Edit')}</button> : null}
              <button className="x" onClick={() => setViewing(null)}>×</button></div>
            <p className="muted small"><code>{viewing.path}</code></p>
            <pre className="skill-text">{viewing.text}</pre>
          </div>
        </div>
      ) : null}

      {draft ? (
        <div className="modal-backdrop inner" onClick={e => { e.stopPropagation(); if (!busy) setDraft(null); }}>
          <div className="modal skill-edit" onClick={e => e.stopPropagation()}>
            <div className="modal-head"><h2>{t(draft.id ? 'Edit skill' : 'New skill')}</h2><span className="spacer" /><button className="x" onClick={() => setDraft(null)}>×</button></div>
            <label className="block">{t('Name')}
              <input className="skill-name" maxLength={80} value={draft.name} onChange={e => setDraft({ ...draft, name: e.target.value })} placeholder={t('e.g. Release notes')} />
              {!draft.id ? <span className="muted small">{t('The agent calls it /{0}.', slugOf(draft.name) || '…')}</span> : null}
            </label>
            <label className="block">{t('Description (the agent decides from this when to load the skill)')}
              <textarea className="skill-desc" rows={2} maxLength={500} value={draft.description} onChange={e => setDraft({ ...draft, description: e.target.value })} />
            </label>
            <label className="block">{t('Instructions')}
              <textarea className="skill-body code-input" rows={12} maxLength={64000} value={draft.body} onChange={e => setDraft({ ...draft, body: e.target.value })} />
            </label>
            <label className="check"><input type="checkbox" checked={draft.enabled} onChange={e => setDraft({ ...draft, enabled: e.target.checked })} /> {t('Enabled')}</label>
            {draftError ? <div className="error-box">{draftError}</div> : null}
            <div className="row">
              <span className="muted small">{t('Saved as SKILL.md in your skills folder; the agent picks it up at its next step.')}</span><span className="spacer" />
              <button onClick={() => setDraft(null)} disabled={busy === 'save'}>{t('Cancel')}</button>
              <button className="primary save-skill" disabled={busy === 'save' || !draft.name.trim() || !draft.body.trim()} onClick={() => void save()}>{t(busy === 'save' ? 'Saving…' : 'Save')}</button>
            </div>
          </div>
        </div>
      ) : null}

      {confirm ? (
        <div className="modal-backdrop inner" onClick={e => { e.stopPropagation(); setConfirm(null); }}>
          <div className="modal compact" onClick={e => e.stopPropagation()}>
            <h3>{t('Delete skill?')}</h3>
            <p>{t('Remove "{0}"? A backup copy is kept in {1}.', confirm.name, data?.dirs.removed ?? '')}</p>
            <div className="row"><span className="spacer" />
              <button onClick={() => setConfirm(null)}>{t('Cancel')}</button>
              <button className="primary danger confirm-delete" onClick={() => { const s = confirm; setConfirm(null); void act(s.id, () => api.deleteSkill(s.id)); }}>{t('Delete')}</button>
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}
