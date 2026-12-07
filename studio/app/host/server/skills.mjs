/**
 * The Skills page: every skill the agent (DeepSeek Harness) can use, where it comes from, and whether it is switched on.
 *
 * Built like Strata's skills (app/host/server/index.mjs `skills()` / `syncAgentSkills()`, MIT), rewritten for Q4RT Studio:
 *   - bundled  `<host>/skills/<name>/SKILL.md`      shipped with the app, read-only
 *   - user     `<data>/skills/<name>/SKILL.md`      written in the app: create, edit, delete
 *   - shared   `<agentsHome>/skills/...`            the person's shared agent skills (~/.agents/skills), read-only
 * Every enabled or disabled skill is written into one folder, `<data>/agent/skills-live`, by `materializeSkills` (ported from Strata). That folder
 * is the only skill root the Harness scans (skill-filesystem `customSkillDirs`, `includeDefaultRoots: false`), so the list on the page is exactly
 * what the agent sees. The Harness watches the folder: a skill saved here is in the agent's catalog for its next step, without a restart.
 * A disabled skill is written with `disable-model-invocation: true` (the agent does not offer it); the original file is never touched.
 */
import { existsSync, mkdirSync, readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { join, resolve, dirname } from 'node:path';
import { homedir } from 'node:os';
import { readJson, writeAtomic, HttpError } from './util.mjs';
import { archiveSkillFolder, materializeSkills, parseSkillFile, skillFileText, skillSlug } from './skill-files.mjs';

export const SOURCES = ['user', 'shared', 'bundled'];
const LIMITS = { name: 80, description: 500, body: 64_000 };

/** A skill file that already keeps itself away from the model (`disable-model-invocation: true` in its frontmatter) starts switched off. */
const hiddenIn = text => /^disable-model-invocation:\s*["']?(true|yes|on|1)["']?\s*$/mi.test(/^﻿?---\r?\n([\s\S]*?)\r?\n---/.exec(String(text ?? ''))?.[1] ?? '');

/** Read one root: `<name>/SKILL.md` folders and flat `<name>.md` files (the two forms the Harness's skill-filesystem reads). */
export function scanRoot(root, source) {
  const out = [];
  let entries = [];
  try { entries = readdirSync(root, { withFileTypes: true }); } catch { return out; }
  for (const e of entries) {
    if (e.name.startsWith('.')) continue;
    let file = null, dir = null, folder = e.name;
    if (e.isDirectory()) { dir = join(root, e.name); file = join(dir, 'SKILL.md'); if (!existsSync(file)) continue; }
    else if (e.isFile() && /\.md$/i.test(e.name) && source !== 'user') { file = join(root, e.name); folder = e.name.replace(/\.md$/i, ''); }
    else continue;
    let text = '';
    try { text = readFileSync(file, 'utf8'); } catch { continue; }
    const parsed = parseSkillFile(text);
    const slug = skillSlug(parsed.name || folder);
    out.push({
      id: `${source}:${folder}`, source, folder, slug,
      name: parsed.title || parsed.name || folder,
      description: parsed.description || '',
      body: parsed.body,
      path: file, dir,
      defaultEnabled: !hiddenIn(text),
      editable: source === 'user',
      bytes: Buffer.byteLength(text),
      problem: !slug ? 'no-name' : !parsed.body.trim() ? 'empty' : null,
    });
  }
  return out.sort((a, b) => a.folder.localeCompare(b.folder));
}

function checkText(key, value, required) {
  const v = String(value ?? '');
  if (required && !v.trim()) throw new HttpError(400, key === 'body' ? 'Write the instructions the assistant should follow.' : `Give the skill a ${key}.`, 'skill-invalid');
  if (v.length > LIMITS[key]) throw new HttpError(400, `The ${key} is too long (at most ${LIMITS[key]} characters).`, 'skill-invalid');
  return key === 'body' ? v : v.trim();
}

export function createSkills({ dataDir, bundledDir, agentsHome = process.env.DSH_AGENTS_HOME || join(homedir(), '.agents'), log = () => {} }) {
  const userDir = join(dataDir, 'skills');
  const liveDir = join(dataDir, 'agent', 'skills-live');
  const removedDir = join(dataDir, 'skills-removed');
  const prefsFile = join(dataDir, 'skill-prefs.json');
  const roots = { user: userDir, shared: join(agentsHome, 'skills'), bundled: bundledDir };
  let prefs = readJson(prefsFile, {}) ?? {};
  if (!prefs.enabled || typeof prefs.enabled !== 'object') prefs.enabled = {};
  let agentNames = new Map();

  const scan = () => SOURCES.flatMap(source => (roots[source] ? scanRoot(roots[source], source) : []))
    .map(s => ({ ...s, enabled: prefs.enabled[s.id] ?? s.defaultEnabled }));

  /** Write the agent's folder from the current list (only changed files are rewritten). */
  function sync(list = scan()) {
    try {
      const usable = list.filter(s => !s.problem);
      agentNames = materializeSkills(liveDir, usable, new Map(usable.filter(s => s.dir).map(s => [s.id, s.dir])));
    } catch (e) { log(`skills · could not write the agent skills folder: ${e.message}`); }
    return list;
  }

  const publicSkill = s => ({ id: s.id, source: s.source, name: s.name, slug: s.slug, agentName: agentNames.get(s.id) ?? null, description: s.description, path: s.path, enabled: s.enabled, editable: s.editable, bytes: s.bytes, problem: s.problem });

  function must(id) {
    const s = scan().find(x => x.id === id);
    if (!s) throw new HttpError(404, 'That skill is not there any more.', 'skill-missing');
    return s;
  }
  function savePrefs() { writeAtomic(prefsFile, JSON.stringify(prefs, null, 2)); }

  function userFolder(folder) {
    const dir = resolve(userDir, folder);
    if (!folder || dirname(dir) !== resolve(userDir)) throw new HttpError(400, 'That skill folder cannot be changed safely.', 'skill-path');
    return dir;
  }

  return {
    dirs: { user: userDir, live: liveDir, shared: roots.shared, bundled: bundledDir, removed: removedDir },
    sync: () => { sync(); },
    list() { const list = sync(); return list.map(publicSkill); },
    get(id) {
      const s = must(id);
      let text = '';
      try { text = readFileSync(s.path, 'utf8'); } catch { /* gone between scan and read */ }
      return { ...publicSkill(s), body: s.body, text };
    },
    create({ name, description, body, enabled = true }) {
      const title = checkText('name', name, true);
      const slug = skillSlug(title);
      if (!slug) throw new HttpError(400, 'Give the skill a name with letters or numbers in it.', 'skill-invalid');
      const desc = checkText('description', description, false);
      const text = checkText('body', body, true);
      const dir = join(userDir, slug);
      if (existsSync(dir)) throw new HttpError(409, `You already have a skill called "${slug}". Choose another name, or edit the one you have.`, 'skill-exists');
      mkdirSync(dir, { recursive: true });
      writeFileSync(join(dir, 'SKILL.md'), skillFileText({ name: slug, title: title !== slug ? title : null, description: desc || title, body: text }));
      const id = `user:${slug}`;
      if (enabled === false) { prefs.enabled[id] = false; savePrefs(); }
      sync();
      return this.get(id);
    },
    update(id, { name, description, body }) {
      const s = must(id);
      if (!s.editable) throw new HttpError(400, 'Only skills written in this app can be edited. Switch this one off instead, or copy it into a new skill.', 'skill-readonly');
      const title = name === undefined ? s.name : checkText('name', name, true);
      const desc = description === undefined ? s.description : checkText('description', description, false);
      const text = body === undefined ? s.body : checkText('body', body, true);
      const file = join(userFolder(s.folder), 'SKILL.md');
      writeFileSync(file, skillFileText({ name: s.slug || s.folder, title: title !== (s.slug || s.folder) ? title : null, description: desc || title, body: text }));
      sync();
      return this.get(id);
    },
    remove(id) {
      const s = must(id);
      if (!s.editable) throw new HttpError(400, 'Only skills written in this app can be deleted. Switch this one off instead.', 'skill-readonly');
      const dir = userFolder(s.folder);
      if (existsSync(dir) && statSync(dir).isDirectory()) archiveSkillFolder(dir, removedDir);
      delete prefs.enabled[id]; savePrefs();
      sync();
      return { ok: true, backupDir: removedDir };
    },
    setEnabled(id, enabled) {
      must(id);
      prefs.enabled[id] = !!enabled; savePrefs();
      sync();
      return this.get(id);
    },
  };
}
