/**
 * The agent bridge: Q4RT Studio chats as DeepSeek Harness sessions.
 *
 * Rewritten for Q4RT Studio after Strata's app/host/server/agent/agent-bridge.mjs (MIT), using the same Harness Remotes:
 *   session/create, session/selectModel, session/projections + commands/execute `/permission <preset>` (the chat's mode),
 *   commands/execute `/q4rt-gate` (the Manual gate is loaded), session/follow (events + live assistant stream),
 *   session/prompt, session/cancel, and `$events` waterfalls answered with `$events/result` (approvals).
 * Not carried over (yet): goals UI, plan runner, turn guard, tool-call repair proxy, helper-agent rows, question cards,
 * context fit check, wake-ups of turns the Harness starts by itself.
 *
 * One Harness process, one session per chat. Stop cancels that chat's session and waits for the turn to end; the process is
 * never killed to implement Stop. The process is restarted (when idle) if the profile changes: a new model route, or a change
 * in Settings -> Tools / MCP.
 */
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { randomUUID } from 'node:crypto';
import { GatewayClient } from './gateway-client.mjs';
import { HarnessProcess, resolveHarness, redact, stopStaleAgent } from './harness-runtime.mjs';
import { StatusReporter } from './status.mjs';
import { buildProfile, routeFor, MODE_PRESETS, modeOf, effortOf } from './profile.mjs';
import { TurnProjector } from './events.mjs';

export class AgentUnavailable extends Error {
  constructor(message, code, details) { super(message); this.code = code; this.details = details; }
}

/** Attached pictures (data URLs) as Harness image prompt parts (Strata's imageParts). */
export function imageParts(images) {
  return (Array.isArray(images) ? images : []).map(i => {
    const m = /^data:(image\/(?:png|jpeg|webp|gif));base64,(.+)$/.exec(String(i?.url ?? ''));
    return m ? { type: 'image', mediaType: m[1], data: m[2], name: String(i.name ?? 'Picture').slice(0, 120) } : null;
  }).filter(Boolean);
}

/** A fresh session for a chat that already has messages: the earlier conversation goes into the first prompt. */
export function withEarlierConversation(history, message, maxChars = 24_000) {
  const lines = [];
  let used = 0;
  for (const m of [...history].reverse()) {
    const text = `${m.role === 'user' ? 'User' : 'Assistant'}: ${String(m.content ?? '').trim()}`;
    if (used + text.length > maxChars) break;
    lines.unshift(text); used += text.length;
  }
  if (!lines.length) return message;
  return `Earlier in this conversation (for context):\n\n${lines.join('\n\n')}\n\n---\n\nThe new message:\n\n${message}`;
}

const deferred = () => { let resolveFn; const promise = new Promise(r => { resolveFn = r; }); return { promise, resolve: resolveFn }; };
const withTimeout = (promise, ms, what) => Promise.race([promise, new Promise((_, rej) => setTimeout(() => rej(new Error(`${what} timed out after ${ms / 1000}s`)), ms))]);

export function createAgentBridge({ dataDir, connections, settings, skillsDir = null, log = () => {}, env = process.env, nodePath = process.execPath, startTimeoutMs = 120_000, controlRpcMs = 15_000 }) {
  const root = join(dataDir, 'agent');
  const home = join(root, 'home');
  const sessionsFile = join(root, 'sessions.json');
  mkdirSync(root, { recursive: true });

  /** chatId -> { sessionId, cwd, selected, createdAt } */
  let sessionMap = {};
  if (existsSync(sessionsFile)) { try { sessionMap = JSON.parse(readFileSync(sessionsFile, 'utf8')) ?? {}; } catch { sessionMap = {}; } }
  const persist = () => { const tmp = `${sessionsFile}.${randomUUID()}.tmp`; writeFileSync(tmp, JSON.stringify(sessionMap, null, 2)); renameSync(tmp, sessionsFile); };

  /** Every (connection, model) a chat has used, so one profile serves all of them: "connectionId\u0000modelId" -> contextMax */
  const knownRoutes = new Map();
  let rt = null;            // { hp, gw, profile, clientId, generation, events, gateChecked }
  let generation = 0;
  let starting = null;
  let lastError = null;
  const turns = new Map();  // chatId -> turn (or a reservation while it starts)
  const pending = new Map(); // `${sessionId}:${callId}` -> { eventId, clientId }

  const harness = () => resolveHarness({ env });

  function currentProfile() {
    const s = settings();
    const conns = connections();
    const routes = [];
    for (const [key, contextMax] of knownRoutes) {
      const [connectionId, modelId] = key.split('\u0000');
      const connection = conns.find(c => c.id === connectionId);
      if (connection) routes.push({ connection, modelId, contextMax });
    }
    return buildProfile({ routes, tools: s.tools ?? {}, mcpServers: s.mcpServers ?? {}, skillsDir });
  }

  function status() {
    const h = harness();
    if (!h.ok) return { state: 'unavailable', reason: 'The agent (DeepSeek Harness) is not installed. Chat mode works without it.', detail: h.reason, code: 'component-missing' };
    return {
      state: rt?.hp.running ? 'ready' : starting ? 'starting' : lastError ? 'error' : 'idle',
      reason: lastError ? 'The agent could not start. See details.' : null,
      detail: lastError,
      harness: { version: h.version, dir: h.dir },
      runtime: rt?.hp.running ? { pid: rt.hp.pid, generation: rt.generation, routes: rt.profile.routes.map(r => `${r.route}/${r.modelId}`) } : null,
      activeTurns: [...turns.values()].filter(t => t.sessionId).length,
      pendingApprovals: pending.size,
    };
  }

  const rpc = (runtime, method, args) => runtime.gw.rpc(method, args, { signal: AbortSignal.timeout(controlRpcMs) });

  function onHostEvent(runtime, value) {
    if (value.type === 'ready') { runtime.clientId = value.clientId; return; }
    if (value.type === 'waterfall' && value.event === 'approval/request') {
      const r = value.request ?? {};
      if (r.callId) pending.set(`${value.agentId}:${r.callId}`, { eventId: value.eventId, clientId: runtime.clientId, at: Date.now() });
    } else if (value.type === 'waterfall' && value.event === 'user-questions/request') {
      // no question card yet: declare it unanswerable so the agent goes on (it can ask in plain text)
      void runtime.gw.answerEvent({ clientId: runtime.clientId, eventId: value.eventId, outcome: 'next' }).catch(() => {});
    } else if (value.type === 'cancel') {
      for (const [k, v] of pending) if (v.eventId === value.eventId) pending.delete(k);
    }
  }

  async function startRuntime(profile) {
    const h = harness();
    if (!h.ok) throw new AgentUnavailable('The agent (DeepSeek Harness) is not installed. Chat mode works without it.', 'component-missing', h.reason);
    mkdirSync(home, { recursive: true });
    const stale = stopStaleAgent(join(root, 'harness.pid'));
    if (stale) log(`agent · stopped a leftover Harness process (pid ${stale})`);
    const patchFile = join(root, `profile-${profile.signature}.patch.yml`);
    writeFileSync(patchFile, profile.patch);
    const hp = new HarnessProcess({
      harness: h, home, patchFile, cwd: join(root, 'run'), env: profile.env, nodePath,
      logFile: join(root, 'harness.log'), pidFile: join(root, 'harness.pid'),
      onExit: exit => {
        log(`agent · the Harness process exited (code ${exit.code})`);
        if (rt?.hp === hp) { lastError = `The agent process stopped (code ${exit.code}). See ${join(root, 'harness.log')}.`; rt = null; }
        for (const t of turns.values()) if (t.runtime?.hp === hp) t.fail?.('The agent process stopped before this turn finished.');
      },
    });
    const info = await hp.start({ timeoutMs: startTimeoutMs });
    const gw = new GatewayClient({ baseUrl: info.baseUrl, token: info.token });
    try { await gw.connect({ signal: AbortSignal.timeout(controlRpcMs) }); } catch (e) { gw.close(); await hp.stop(); throw e; }
    const next = { hp, gw, profile, clientId: null, generation: ++generation, events: null, gateChecked: false };
    next.events = gw.openStream('$events', {}, { onItem: v => onHostEvent(next, v), onError: e => log(`agent · event stream: ${redact(e.message, Object.values(profile.env))}`) });
    log(`agent · Harness ${h.version ?? ''} ready (pid ${hp.pid}, ${profile.routes.length} route(s))`);
    return next;
  }

  /** A runtime whose profile has this route and the current tools; restarts the Harness (when no other turn runs) if needed. */
  async function ensureRuntime(chatId, connectionId, modelId) {
    for (;;) {
      if (starting) { await starting.catch(() => {}); continue; }
      const profile = currentProfile();
      const route = routeFor(profile, connectionId, modelId);
      if (!route) throw new AgentUnavailable('This model is not available to the agent. Pick the model again.', 'model-unavailable');
      if (rt?.hp.running && rt.profile.signature === profile.signature) return { runtime: rt, route };
      const others = [...turns.entries()].filter(([id, t]) => id !== chatId && t.sessionId).length;
      if (rt?.hp.running && others > 0) {
        // another chat is working on the running Harness: use it if it already knows this route
        const known = rt.profile.routes.find(r => r.connectionId === connectionId && r.modelId === modelId);
        if (known) return { runtime: rt, route: known };
        throw new AgentUnavailable('Another chat is still working with the agent and the model list changed. Try again when it has finished.', 'agent-busy');
      }
      starting = (async () => {
        if (rt) { const old = rt; rt = null; old.events?.close(); old.gw.close(); await old.hp.stop(); }
        try { rt = await startRuntime(profile); lastError = null; }
        catch (e) {
          lastError = redact(String(e.message ?? e), Object.values(profile.env));
          throw e instanceof AgentUnavailable ? e : new AgentUnavailable('The agent could not start.', 'agent-start-failed', lastError);
        }
      })();
      try { await starting; } finally { starting = null; }
    }
  }

  async function sessionFor(chatId, cwd, runtime) {
    const known = sessionMap[chatId];
    if (known && known.cwd && resolve(known.cwd) === resolve(cwd)) return { sessionId: known.sessionId, fresh: false };
    let created = null;
    const deadline = Date.now() + 60_000;
    for (;;) {
      try { created = await rpc(runtime, 'session/create', { request: { cwd } }); break; }
      catch (e) { if (Date.now() > deadline) throw e; await new Promise(r => setTimeout(r, 1500)); }   // the Harness may still be loading plugins
    }
    sessionMap[chatId] = { sessionId: created.sessionId, cwd, createdAt: new Date().toISOString() };
    persist();
    return { sessionId: created.sessionId, fresh: true };
  }

  async function applyMode(runtime, sessionId, mode) {
    const want = MODE_PRESETS[mode].key;
    const read = async () => (await rpc(runtime, 'session/projections', { request: { sessionId, keys: ['permissions'] } }))?.values?.permissions?.currentValue ?? null;
    try {
      if (await read() !== want) {
        const done = await rpc(runtime, 'commands/execute', { agentId: sessionId, line: `/permission ${want}`, submittedAttachments: [] });
        if (done?.result?.kind !== 'success') throw new Error(done?.result?.text ?? 'the agent did not recognise the command');
        const now = await read();
        if (now !== want) throw new Error(`the session reports "${now}" instead of "${want}"`);
      }
    } catch (e) {
      throw new AgentUnavailable(`Could not set this chat to ${MODE_PRESETS[mode].name} mode, so nothing ran. Try again.`, 'mode-unavailable', e.message);
    }
    if (mode === 'manual' && !runtime.gateChecked) {
      try {
        const probe = await rpc(runtime, 'commands/execute', { agentId: sessionId, line: '/q4rt-gate', submittedAttachments: [] });
        if (probe?.result?.kind !== 'success' || !String(probe.result.text ?? '').includes('q4rt-gate active')) throw new Error('the approval gate is not loaded');
        runtime.gateChecked = true;
      } catch (e) {
        throw new AgentUnavailable('Could not make sure the agent asks before changing anything, so nothing ran.', 'mode-unavailable', e.message);
      }
    }
  }

  /** One agent turn, streamed as frames to `onFrame`. A closed page (`signal`) does not stop the turn; Stop does. */
  async function runTurn({ chatId, message, history = [], images = [], connection, model, contextMax = null, mode, thinking, workspacePath, signal, onFrame }) {
    if (turns.has(chatId)) throw new AgentUnavailable('This chat is still working. Stop it or wait for it to finish.', 'turn-active');
    const reservation = { starting: true };
    turns.set(chatId, reservation);
    const appliedMode = modeOf(mode);
    let attached = true;
    signal?.addEventListener('abort', () => { attached = false; }, { once: true });
    const emit = frame => { if (attached) { try { onFrame(frame); } catch { attached = false; } } };
    const reporter = new StatusReporter({ emit });
    const requestId = `req-${randomUUID()}`;
    emit({ type: 'queued', requestId });
    reporter.set({ phase: 'starting', code: 'starting', text: 'Starting the agent…' });

    knownRoutes.set(`${connection.id}\u0000${model}`, contextMax);
    let runtime, route, sessionId, fresh;
    try {
      ({ runtime, route } = await ensureRuntime(chatId, connection.id, model));
      const cwd = workspacePath && String(workspacePath).trim() ? resolve(String(workspacePath).trim()) : join(root, 'workspaces', chatId);
      mkdirSync(cwd, { recursive: true });
      ({ sessionId, fresh } = await sessionFor(chatId, cwd, runtime));
      runtime.lastSessionId = sessionId;
      const level = effortOf(thinking ?? 'high');
      const wanted = `${runtime.generation}/${route.route}/${model}/${level}`;
      if (sessionMap[chatId].selected !== wanted) {
        try { await rpc(runtime, 'session/selectModel', { request: { sessionId, provider: route.route, model, ...(level ? { reasoningEffort: level } : {}) } }); }
        catch (e) {
          if (e.code === 'session/not-found') { delete sessionMap[chatId]; persist(); }
          throw new AgentUnavailable(`The agent could not use ${model}. Try again.`, 'model-unavailable', e.message);
        }
        sessionMap[chatId].selected = wanted; persist();
      }
      await applyMode(runtime, sessionId, appliedMode);
    } catch (e) {
      if (turns.get(chatId) === reservation) turns.delete(chatId);
      reporter.clear();
      throw e;
    }
    if (reservation.stopped) { turns.delete(chatId); reporter.clear(); emit({ type: 'done', finishReason: 'aborted', cancelled: true, usageSource: 'unavailable' }); return { cancelled: true }; }

    const projector = new TurnProjector({ policy: MODE_PRESETS[appliedMode].approval, window: route.contextWindow, catchUp: false });
    projector.onStatus = update => reporter.set(update);
    const ended = deferred();
    const turn = { chatId, sessionId, runtime, projector, live: false, lastSeq: -1, finished: false, settle: null, follow: null, stopping: false, fail: reason => finish(reason) };
    turns.set(chatId, turn);

    function finish(failure = null) {
      if (turn.finished) return;
      turn.finished = true;
      clearTimeout(turn.settle);
      turn.follow?.close();
      reporter.clear();
      if (failure && !projector.ended) projector.ended = { kind: 'error', error: { message: String(failure) } };
      for (const f of projector.finish({ model, contextMax: route.contextWindow })) emit(f);
      turns.delete(chatId);
      for (const k of [...pending.keys()]) if (k.startsWith(`${sessionId}:`)) pending.delete(k);
      ended.resolve();
    }

    emit({ type: 'start', model, contextMax: route.contextWindow, agent: true, mode: appliedMode, sessionId, requestId });

    const snapshot = deferred();
    turn.follow = runtime.gw.openStream('session/follow', { request: { address: { kind: 'session', sessionId }, assistantStream: true } }, {
      onItem: item => {
        if (item.type === 'snapshot') { if (turn.lastSeq < 0) turn.lastSeq = item.cursor ?? -1; snapshot.resolve(); return; }
        handle(item);
      },
      onEnd: () => { if (!turn.finished) finish('The agent closed the session stream.'); },
      onError: e => { if (!turn.finished) finish(`The agent lost the session stream: ${e.message}`); },
    });

    function handle(item) {
      if (turn.finished) return;
      if (item.type === 'event') {
        const e = item.event;
        if (typeof e.seq === 'number') { if (e.seq <= turn.lastSeq) return; turn.lastSeq = e.seq; }
        // the turn is ours from the user message that carries our request id
        if (!turn.live) { if (e.type === 'user/message' && e.data?.source?.rpcId === requestId) turn.live = true; return; }
      } else if (!turn.live) return;
      for (const f of projector.consume(item)) emit(f);
      if (item.type === 'event') {
        if (item.event.type === 'turn/end') {
          // a helper that reports back starts a new turn on the same session right away; wait a moment before ending
          clearTimeout(turn.settle);
          turn.settle = setTimeout(() => finish(null), turn.stopping ? 50 : 700);
        } else if (item.event.type === 'turn/start') clearTimeout(turn.settle);
      }
    }

    try { await withTimeout(snapshot.promise, 20_000, 'opening the session stream'); }
    catch (e) { finish(e.message); return { error: true }; }

    const prompt = fresh && history.length ? withEarlierConversation(history, message) : message;
    reporter.set({ phase: 'waiting', code: 'reading-prompt', text: 'Reading your message…' });
    try {
      await rpc(runtime, 'session/prompt', { request: { requestId, sessionId, mode: 'queue', content: [{ type: 'text', text: prompt }, ...imageParts(images)] } });
    } catch (e) {
      if (!turn.live) { finish(`The agent did not accept the message: ${e.message}`); return { error: true }; }
    }
    await ended.promise;   // the page leaving does not end the turn
    return { sessionId, tokensIn: projector.tokensIn, tokensOut: projector.tokensOut };
  }

  async function approve({ chatId, toolId, decision }) {
    const t = turns.get(chatId);
    const sessionId = t?.sessionId ?? sessionMap[chatId]?.sessionId;
    const key = `${sessionId}:${toolId}`;
    let entry = pending.get(key);
    // the durable `approval/asked` (card) and the waterfall (answerable) come on different streams; a fast click can beat the second
    for (let i = 0; !entry && i < 40; i++) { await new Promise(r => setTimeout(r, 50)); entry = pending.get(key); }
    if (!entry || !rt?.hp.running) throw new AgentUnavailable('That request is no longer waiting for an answer.', 'approval-gone');
    pending.delete(key);
    await rt.gw.answerEvent({ clientId: entry.clientId ?? rt.clientId, eventId: entry.eventId, outcome: decision === 'approve' ? 'allowed-once' : 'rejected' });
    return { ok: true };
  }

  async function stop(chatId) {
    const t = turns.get(chatId);
    if (!t) return;
    if (!t.sessionId) { t.stopped = true; return; }   // still starting: the start is cancelled before the prompt goes out
    t.stopping = true;
    // answer what is waiting with "rejected" so nothing runs after Stop
    for (const [k, v] of [...pending]) if (k.startsWith(`${t.sessionId}:`)) { pending.delete(k); void t.runtime.gw.answerEvent({ clientId: v.clientId, eventId: v.eventId, outcome: 'rejected' }).catch(() => {}); }
    try { await rpc(t.runtime, 'session/cancel', { request: { sessionId: t.sessionId } }); } catch (e) { log(`agent · cancel: ${e.message}`); }
    const deadline = Date.now() + 15_000;
    while (turns.get(chatId) === t && Date.now() < deadline) await new Promise(r => setTimeout(r, 100));
    if (turns.get(chatId) === t) t.fail('Stopped.');
  }

  async function shutdown() {
    for (const t of turns.values()) t.fail?.('The app is closing.');
    if (rt) { const old = rt; rt = null; old.events?.close(); old.gw.close(); await old.hp.stop(); }
  }

  /** The skills the running Harness offers (`skills/list` of the last session used), or null when no agent session is open. */
  async function skillsSeen() {
    const runtime = rt;
    if (!runtime?.hp.running || !runtime.lastSessionId) return null;
    try {
      const r = await runtime.gw.rpc('skills/list', { request: { sessionId: runtime.lastSessionId } }, { signal: AbortSignal.timeout(3000) });
      return Array.isArray(r?.skills) ? r.skills.map(x => ({ name: String(x.name), description: String(x.description ?? ''), path: x.path ?? null, modelInvocable: x.modelInvocable !== false })) : null;
    } catch (e) { log(`agent · skills/list: ${e.message}`); return null; }
  }

  return {
    status, runTurn, approve, stop, shutdown, skillsSeen,
    forgetChat: chatId => { if (sessionMap[chatId]) { delete sessionMap[chatId]; persist(); } },
    workspaces: () => [...new Set(Object.values(sessionMap).map(s => s.cwd).filter(Boolean))],
    settingsChanged: () => { /* the next turn compares the profile signature and restarts the Harness when idle */ },
  };
}
