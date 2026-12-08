import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, writeFileSync, readFileSync, existsSync, readdirSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createSkills, scanRoot } from '../server/skills.mjs';
import { normalizeMetrics, slotStates, createMonitor, normalizeOffload, offloadRecent, normalizeExperts } from '../server/monitor.mjs';
import { buildProfile } from '../server/agent/profile.mjs';
import { TOOL_GROUPS } from '../server/agent/tools-catalog.mjs';

const temp = () => mkdtempSync(join(tmpdir(), 'q4rt-test-'));
const skillMd = (name, description, body, extra = '') => `---\nname: ${name}\ndescription: ${description}\n${extra}---\n\n${body}\n`;

function setup() {
  const root = temp();
  const bundled = join(root, 'bundled'); mkdirSync(join(bundled, 'code-review'), { recursive: true });
  writeFileSync(join(bundled, 'code-review', 'SKILL.md'), skillMd('code-review', 'Reviews code.', 'Correctness first.'));
  const agents = join(root, 'agents'); mkdirSync(join(agents, 'skills', 'shared-one'), { recursive: true });
  writeFileSync(join(agents, 'skills', 'shared-one', 'SKILL.md'), skillMd('shared-one', 'A shared skill.', 'Shared body.', 'disable-model-invocation: true\n'));
  writeFileSync(join(agents, 'skills', 'flat.md'), skillMd('flat', 'A flat skill.', 'Flat body.'));
  writeFileSync(join(agents, 'skills', 'shared-one', 'helper.py'), 'print(1)\n');
  const data = join(root, 'data');
  return { root, data, skills: createSkills({ dataDir: data, bundledDir: bundled, agentsHome: agents }) };
}

test('skills: every source is listed and written into the agent folder', () => {
  const { root, data, skills } = setup();
  try {
    const list = skills.list();
    assert.deepEqual(list.map(s => s.id).sort(), ['bundled:code-review', 'shared:flat', 'shared:shared-one']);
    const shared = list.find(s => s.id === 'shared:shared-one');
    assert.equal(shared.enabled, false, 'a file with disable-model-invocation starts switched off');
    assert.equal(shared.editable, false);
    const live = join(data, 'agent', 'skills-live');
    assert.match(readFileSync(join(live, 'code-review', 'SKILL.md'), 'utf8'), /^---\nname: code-review\ndescription: "Reviews code\."\n---/);
    assert.match(readFileSync(join(live, 'shared-one', 'SKILL.md'), 'utf8'), /disable-model-invocation: true/);
    assert.ok(existsSync(join(live, 'shared-one', 'helper.py')), 'files beside SKILL.md travel with it');
    assert.ok(existsSync(join(live, 'flat', 'SKILL.md')));
  } finally { rmSync(root, { recursive: true, force: true }); }
});

test('skills: create, edit, disable, delete a user skill', () => {
  const { root, data, skills } = setup();
  try {
    const made = skills.create({ name: 'Q4RT Smoke', description: 'Says the magic word.', body: 'Answer with the word PAPAYA.' });
    assert.equal(made.id, 'user:q4rt-smoke');
    assert.equal(made.name, 'Q4RT Smoke');
    assert.match(made.text, /^---\nname: q4rt-smoke\ntitle: "Q4RT Smoke"\n/);
    const live = join(data, 'agent', 'skills-live', 'q4rt-smoke', 'SKILL.md');
    assert.match(readFileSync(live, 'utf8'), /PAPAYA/);
    assert.throws(() => skills.create({ name: 'q4rt smoke', body: 'x' }), /already have a skill/);
    assert.throws(() => skills.create({ name: '!!!', body: 'x' }), /letters or numbers/);
    assert.throws(() => skills.create({ name: 'no body', body: '  ' }), /instructions/);

    skills.update(made.id, { description: 'Changed.', body: 'Answer with the word MANGO.' });
    assert.match(readFileSync(live, 'utf8'), /MANGO/);
    assert.match(readFileSync(join(data, 'skills', 'q4rt-smoke', 'SKILL.md'), 'utf8'), /description: "Changed\."/);

    skills.setEnabled(made.id, false);
    assert.match(readFileSync(live, 'utf8'), /disable-model-invocation: true/);
    assert.doesNotMatch(readFileSync(join(data, 'skills', 'q4rt-smoke', 'SKILL.md'), 'utf8'), /disable-model-invocation/, 'the original file is not touched');
    assert.equal(createSkills({ dataDir: data, bundledDir: join(root, 'bundled'), agentsHome: join(root, 'agents') }).list().find(s => s.id === made.id).enabled, false, 'the switch is saved');

    assert.throws(() => skills.update('bundled:code-review', { body: 'x' }), /Only skills written in this app/);
    assert.throws(() => skills.remove('shared:flat'), /Only skills written in this app/);

    skills.remove(made.id);
    assert.ok(!existsSync(join(data, 'skills', 'q4rt-smoke')));
    assert.equal(readdirSync(join(data, 'skills-removed')).length, 1, 'a backup is kept');
    assert.ok(!skills.list().some(s => s.id === made.id));
    assert.ok(!existsSync(live), 'gone from the agent folder too');
  } finally { rmSync(root, { recursive: true, force: true }); }
});

test('skills: a user skill and a bundled one with the same name both reach the agent', () => {
  const { root, skills } = setup();
  try {
    skills.create({ name: 'code-review', description: 'Mine.', body: 'My review rules.' });
    const list = skills.list();
    assert.equal(list.find(s => s.id === 'user:code-review').agentName, 'code-review');
    assert.equal(list.find(s => s.id === 'bundled:code-review').agentName, 'code-review-2');
  } finally { rmSync(root, { recursive: true, force: true }); }
});

test('skills: user folder ignores flat files and folders without SKILL.md', () => {
  const root = temp();
  try {
    mkdirSync(join(root, 'empty-folder'));
    writeFileSync(join(root, 'loose.md'), skillMd('loose', 'x', 'y'));
    assert.equal(scanRoot(root, 'user').length, 0);
    assert.equal(scanRoot(root, 'shared').length, 1);
  } finally { rmSync(root, { recursive: true, force: true }); }
});

test('profile: the skills group switches the skill plugins; the agent scans only the app folder', () => {
  assert.ok(TOOL_GROUPS.some(g => g.id === 'skills'));
  const conn = { id: 'c', name: 'C', protocol: 'openai-chat', baseUrl: 'http://127.0.0.1:1/v1', apiKey: '', reasoningFormat: 'q4rt' };
  const preset = p => JSON.parse(p.patch.replace(/^#.*\n/, '')).find(e => e.id === 'preset-standard').config.plugins;
  const on = preset(buildProfile({ routes: [{ connection: conn, modelId: 'm' }], skillsDir: 'C:/data/agent/skills-live' }));
  const fsPlugin = on.find(p => p.id === 'skill-filesystem');
  assert.deepEqual(fsPlugin.config, { customSkillDirs: ['C:/data/agent/skills-live'], includeDefaultRoots: false });
  assert.ok(on.some(p => p.id === 'tool-skill'));
  const off = preset(buildProfile({ routes: [{ connection: conn, modelId: 'm' }], skillsDir: 'x', tools: { off: ['skills'] } }));
  assert.ok(!off.some(p => p.id === 'skill-filesystem' || p.id === 'tool-skill'));
});

const sample = { slots: 8, busy: 3, waiting: 1, prefill: { slot: 2, chunks_left: 1 }, running: [{ slot: 0, prompt: 1234, produced: 56, cached: 1000, greedy: true }, { slot: 5, prompt: 10, produced: 3, cached: 0, greedy: false }], step_ms: [20, 22, 'x', 24], step_rows: [3, 3, 4], tok_s: 61.2, requests_total: 123, tokens_total: 45678, uptime_s: 3600, model: 'qwen4-35b-a3b' };

test('monitor: metrics are normalised and slots get a state', () => {
  const m = normalizeMetrics(sample);
  assert.equal(m.slots, 8);
  assert.deepEqual(m.stepMs, [20, 22, 24]);
  assert.equal(m.prefill.chunksLeft, 1);
  const slots = slotStates(m);
  assert.equal(slots.length, 8);
  assert.deepEqual(slots.map(s => s.state), ['decoding', 'idle', 'prefill', 'idle', 'idle', 'decoding', 'idle', 'idle']);
  assert.equal(slots[0].produced, 56);
  assert.equal(normalizeMetrics(null), null);
  assert.equal(normalizeMetrics([1]), null);
  assert.deepEqual(slotStates(normalizeMetrics({ slots: 2, running: [{ slot: 3 }] })).map(s => s.state), ['idle', 'idle', 'idle', 'decoding']);
});

test('monitor: 404 means no endpoint; history keeps the last minutes; tok/s from tokens_total when missing', async () => {
  let t = 1_000_000;
  const conn = { id: 'c', baseUrl: 'http://h:8011/v1', apiKey: '' };
  const providers = { must: () => conn };
  let reply = { status: 404, body: '' };
  const fetchImpl = async () => ({ status: reply.status, ok: reply.status < 400, text: async () => reply.body });
  const mon = createMonitor({ providers, fetchImpl, historyMs: 10_000, now: () => t });
  let s = await mon.snapshot('c');
  assert.equal(s.url, 'http://h:8011/v1/metrics');
  assert.equal(s.available, false); assert.equal(s.reason, 'no-endpoint');
  reply = { status: 200, body: JSON.stringify({ ...sample, tok_s: undefined, tokens_total: 1000 }) };
  t += 1000; s = await mon.snapshot('c');
  assert.equal(s.available, true); assert.equal(s.metrics.tokS, null);
  reply = { status: 200, body: JSON.stringify({ ...sample, tok_s: undefined, tokens_total: 1050 }) };
  t += 1000; s = await mon.snapshot('c');
  assert.equal(s.metrics.tokS, 50);
  assert.equal(s.history.length, 3);
  t += 200; assert.equal(await mon.snapshot('c'), s, 'a second poll within 0.5 s shares the sample');
  reply = { status: 200, body: 'not json' };
  t += 20_000; s = await mon.snapshot('c');
  assert.equal(s.reason, 'bad-json');
  assert.equal(s.history.length, 1, 'old samples drop out');
  const down = createMonitor({ providers, fetchImpl: async () => { throw Object.assign(new Error('x'), { cause: { code: 'ECONNREFUSED' } }); } });
  s = await down.snapshot('c');
  assert.equal(s.reason, 'unreachable'); assert.match(s.message, /ECONNREFUSED/);
});

test('agent text: a later model request starts a new paragraph', async () => {
  const { TurnProjector } = await import('../server/agent/events.mjs');
  const p = new TurnProjector({ policy: 'never', window: 32768, catchUp: false });
  const text = (attemptId, t) => p.consume({ type: 'assistant-stream', frame: { type: 'chunk', attemptId, chunk: { type: 'text-delta', text: t } } }).filter(f => f.type === 'delta').map(f => f.text).join('');
  assert.equal(text('a1', 'First part.'), 'First part.');
  assert.equal(text('a1', ' Still first.'), ' Still first.');
  assert.equal(text('a2', 'Second request.'), '\n\nSecond request.');
  assert.equal(text('a3', '\nalready a line'), '\nalready a line');
});

test('monitor: MoE offload totals, shares between two samples, per-expert detail', async () => {
  const o1 = { uses: { t0: 900, t1: 50, prefetched: 10, disk: 40 }, stall_s: 1.0, t0_per_layer: 145, t1_slots: 847, t1_used: 800, heat_ranked: true, budget_gb: 17.68 };
  const a = normalizeOffload(o1);
  assert.equal(a.t0PerLayer, 145); assert.equal(a.heatRanked, true); assert.deepEqual(a.uses, { t0: 900, t1: 50, prefetched: 10, disk: 40 });
  assert.equal(normalizeOffload(null), null); assert.equal(normalizeOffload({}), null);
  assert.equal(normalizeMetrics({ ...sample }).offload, null, 'no offload field: null');
  const b = normalizeOffload({ ...o1, uses: { t0: 990, t1: 55, prefetched: 15, disk: 40 }, stall_s: 1.5 });
  const r = offloadRecent(a, b, 1000);
  assert.equal(r.uses, 100); assert.equal(r.t0, 90); assert.equal(r.disk, 0); assert.equal(r.stallMsPerS, 500);
  assert.equal(offloadRecent(b, b, 1000), null, 'idle');
  assert.equal(offloadRecent(b, a, 1000), null, 'counters went back: restart');
  const e = normalizeExperts({ layers: 2, experts: 3, counts: [[1, 2, 3], [4, 5]], tiers: [[0, 1, 2]], layer_uses: [[1, 2, 3, 4]] });
  assert.deepEqual(e.counts, [[1, 2, 3], [4, 5, 0]]); assert.deepEqual(e.tiers, [[0, 1, 2], [2, 2, 2]]); assert.deepEqual(e.layerUses[1], [0, 0, 0, 0]);
  assert.equal(normalizeExperts({ layers: 0, experts: 3 }), null);
  // through the monitor: recent shares and the history sample
  let t = 0, body = { ...sample, offload: o1 };
  const conn = { id: 'c', baseUrl: 'http://h:8011/v1', apiKey: '' };
  const fetchImpl = async url => ({ status: 200, ok: true, text: async () => JSON.stringify(url.endsWith('/experts') ? { layers: 1, experts: 2, counts: [[3, 4]], tiers: [[0, 2]], layer_uses: [[3, 0, 0, 4]] } : body) });
  const mon = createMonitor({ providers: { must: () => conn }, fetchImpl, now: () => t });
  await mon.snapshot('c');
  body = { ...sample, offload: { ...o1, uses: { t0: 990, t1: 55, prefetched: 15, disk: 40 }, stall_s: 1.5 } };
  t += 1000; const s = await mon.snapshot('c');
  assert.equal(s.metrics.offload.recent.t0, 90); assert.equal(s.history.at(-1).stallMsPerS, 500);
  const x = await mon.experts('c');
  assert.equal(x.available, true); assert.deepEqual(x.layerUses, [[3, 0, 0, 4]]);
});
