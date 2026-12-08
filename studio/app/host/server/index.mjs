#!/usr/bin/env node
/**
 * Q4RT Studio host: the HTTP API on 127.0.0.1 and the built UI. Same role as Strata's app/host/server/index.mjs
 * (rewritten): the Tauri shell starts it, the page talks to it, it talks to the model servers and supervises the agent.
 *
 *   node server/index.mjs [--port 47811] [--dist <ui dist folder>]
 *
 * Environment: Q4RT_DATA_DIR (data folder), Q4RT_HARNESS_DIR (the staged DeepSeek Harness), Q4RT_PORT.
 */
import { createServer } from 'node:http';
import { createReadStream, existsSync, statSync, readFileSync } from 'node:fs';
import { extname, join, resolve, normalize, sep, basename } from 'node:path';
import { fileURLToPath } from 'node:url';
import { APP_NAME, APP_VERSION, dataDir, sendJson, readBody, HttpError } from './util.mjs';
import { createSettings } from './settings.mjs';
import { createModelProviders } from './model-providers.mjs';
import { createChatStore, folderBytes } from './chat-store.mjs';
import { createUsage } from './usage.mjs';
import { streamChat } from './inference.mjs';
import { createAgentBridge } from './agent/agent-bridge.mjs';
import { TOOL_GROUPS } from './agent/tools-catalog.mjs';
import { readPreviewFile } from './files.mjs';
import { createSkills } from './skills.mjs';
import { createMonitor } from './monitor.mjs';

const args = process.argv.slice(2);
const opt = (name, fallback) => { const i = args.indexOf(`--${name}`); return i >= 0 ? args[i + 1] : fallback; };
const PORT = Number(opt('port', process.env.Q4RT_PORT ?? 47811));
const HERE = fileURLToPath(new URL('.', import.meta.url));
const DIST = resolve(opt('dist', join(HERE, '..', 'dist')));
const DATA = dataDir();

const log = line => { try { process.stdout.write(`[host] ${new Date().toISOString()} ${line}\n`); } catch { /* closed */ } };

const settings = createSettings({ directory: DATA });
const providers = createModelProviders({ directory: DATA });
const chats = createChatStore({ directory: DATA });
const usage = createUsage({ directory: DATA });
const skills = createSkills({ dataDir: DATA, bundledDir: process.env.Q4RT_BUNDLED_SKILLS || join(HERE, '..', 'skills'), log });
skills.sync();
const monitor = createMonitor({ providers });
/** chatId -> AbortController of a running direct reply */
const running = new Map();

/** The model's window for a connection/model, from /models (cached for a minute). */
const contextCache = new Map();
async function contextOf(conn, model) {
  const key = `${conn.id}/${model}`;
  const hit = contextCache.get(key);
  if (hit && Date.now() - hit.at < 60_000) return hit.value;
  let value = conn.contextMax ?? null;
  try { value = (await providers.models(conn.id, { timeoutMs: 3000 })).find(m => m.id === model)?.contextMax ?? value; } catch { /* unknown */ }
  contextCache.set(key, { at: Date.now(), value });
  return value;
}

const agent = createAgentBridge({
  dataDir: DATA,
  connections: () => providers.all(),
  settings: () => settings.get(),
  contextOf,
  skillsDir: skills.dirs.live,
  log,
});

const MIME = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.css': 'text/css', '.svg': 'image/svg+xml', '.png': 'image/png', '.ico': 'image/x-icon', '.json': 'application/json', '.woff2': 'font/woff2', '.wasm': 'application/wasm', '.mjs': 'text/javascript', '.map': 'application/json' };

function serveStatic(req, res, path) {
  if (!existsSync(DIST)) { res.writeHead(404, { 'content-type': 'text/plain' }); res.end('UI not built. Run `npm run build` in app/host, or use `npm run dev`.'); return; }
  let file = normalize(join(DIST, decodeURIComponent(path)));
  if (!file.startsWith(DIST)) { res.writeHead(403); res.end(); return; }
  if (!existsSync(file) || statSync(file).isDirectory()) file = join(DIST, 'index.html');   // SPA fallback
  res.writeHead(200, { 'content-type': MIME[extname(file)] ?? 'application/octet-stream', 'cache-control': file.endsWith('index.html') ? 'no-store' : 'max-age=3600' });
  createReadStream(file).pipe(res);
}

/** State-changing requests only from our own page (same origin, the Vite dev server, or the Tauri window). */
function originAllowed(req) {
  const origin = req.headers.origin;
  if (!origin) return true;
  try {
    const u = new URL(origin);
    return ['127.0.0.1', 'localhost', 'tauri.localhost'].includes(u.hostname) || u.protocol === 'tauri:';
  } catch { return false; }
}

/** An NDJSON response: one frame per line. Returns emit(frame). */
function ndjson(res) {
  res.writeHead(200, { 'content-type': 'application/x-ndjson; charset=utf-8', 'cache-control': 'no-store', 'x-accel-buffering': 'no' });
  const beat = setInterval(() => { try { res.write('{"type":"beat"}\n'); } catch { /* closed */ } }, 15_000);
  res.on('close', () => clearInterval(beat));
  return frame => { try { res.write(JSON.stringify(frame) + '\n'); } catch { /* the page left */ } };
}

async function chatStream(req, res) {
  const body = await readBody(req);
  const chatId = String(body.chatId ?? '');
  const conn = providers.must(String(body.connectionId ?? settings.get().defaultConnectionId));
  const model = String(body.model ?? '');
  if (!model) throw new HttpError(400, 'Choose a model first.', 'no-model');
  const s = settings.get();
  const sampling = { ...s.sampling, ...(body.sampling ?? {}) };
  const thinking = body.thinking ?? s.thinking;
  const contextMax = await contextOf(conn, model);
  const emit = ndjson(res);

  if (body.mode && body.mode !== 'chat') {
    // Agent turn (Manual / Plan / Bypass) through the DeepSeek Harness.
    const ctrl = new AbortController();
    res.on('close', () => ctrl.abort());
    let last = null;
    skills.sync();   // a SKILL.md changed on disk since the page last looked is in the agent's folder before the turn
    try {
      await agent.runTurn({
        chatId, message: String(body.message ?? ''), history: Array.isArray(body.history) ? body.history : [], images: Array.isArray(body.images) ? body.images : [],
        connection: conn, model, contextMax, mode: body.mode, thinking, workspacePath: body.workspacePath || s.agent.workspace || null,
        signal: ctrl.signal, onFrame: f => { if (f.type === 'done' || f.type === 'error') last = f; emit(f); },
      });
    } catch (e) {
      last = { type: 'error', code: e.code ?? 'AGENT', message: e.message, details: e.details };
      emit({ ...last, notice: true });
    }
    if (last) usage.record({ chatId, model, connectionId: conn.id, agent: true, mode: body.mode, tokensIn: last.tokensIn ?? null, tokensOut: last.tokensOut ?? null, ttftMs: last.ttftMs ?? null, tps: last.tps ?? null, durationMs: last.durationMs ?? null, error: last.type === 'error' ? last.code ?? 'error' : null });
    res.end();
    return;
  }

  const ctrl = new AbortController();
  running.get(chatId)?.abort();
  running.set(chatId, ctrl);
  res.on('close', () => { if (!res.writableFinished) ctrl.abort(); });
  const final = await streamChat({ conn, model, messages: Array.isArray(body.messages) ? body.messages : [], sampling, thinking, contextMax, signal: ctrl.signal, emit });
  if (running.get(chatId) === ctrl) running.delete(chatId);
  usage.record({ chatId, model, connectionId: conn.id, agent: false, tokensIn: final.tokensIn ?? null, tokensOut: final.tokensOut ?? null, ttftMs: final.ttftMs ?? null, tps: final.tps ?? null, durationMs: final.durationMs ?? null, error: final.type === 'error' ? final.code : null });
  res.end();
}

async function route(req, res) {
  const url = new URL(req.url, 'http://127.0.0.1');
  const path = url.pathname;
  const method = req.method ?? 'GET';
  if (!path.startsWith('/api/')) return serveStatic(req, res, path);
  if (method !== 'GET' && !originAllowed(req)) throw new HttpError(403, 'Requests are only accepted from the Q4RT Studio page.');
  let m;

  if (path === '/api/health') return sendJson(res, 200, { ok: true, app: APP_NAME, version: APP_VERSION, dataDir: DATA, pid: process.pid });

  // -- connections and models -------------------------------------------------------------------------------
  if (path === '/api/connections' && method === 'GET') return sendJson(res, 200, providers.list());
  if (path === '/api/connections' && method === 'POST') return sendJson(res, 200, providers.save(await readBody(req)));
  if ((m = /^\/api\/connections\/([^/]+)$/.exec(path)) && method === 'DELETE') { providers.remove(decodeURIComponent(m[1])); return sendJson(res, 200, providers.list()); }
  if (path === '/api/models' && method === 'GET') return sendJson(res, 200, { models: await providers.models(url.searchParams.get('connectionId') ?? settings.get().defaultConnectionId) });
  if (path === '/api/engine' && method === 'GET') return sendJson(res, 200, await providers.engineInfo(url.searchParams.get('connectionId') ?? settings.get().defaultConnectionId));

  // -- settings ------------------------------------------------------------------------------------------------
  if (path === '/api/settings' && method === 'GET') return sendJson(res, 200, { settings: settings.get(), toolGroups: TOOL_GROUPS });
  if (path === '/api/settings' && method === 'PUT') { const next = settings.update(await readBody(req)); agent.settingsChanged?.(); return sendJson(res, 200, { settings: next, toolGroups: TOOL_GROUPS }); }

  // -- chats ---------------------------------------------------------------------------------------------------
  if (path === '/api/chats' && method === 'GET') return sendJson(res, 200, { chats: chats.list() });
  if ((m = /^\/api\/chats\/([^/]+)$/.exec(path))) {
    const id = decodeURIComponent(m[1]);
    if (method === 'GET') return sendJson(res, 200, chats.get(id));
    if (method === 'PUT') return sendJson(res, 200, chats.put(id, await readBody(req)));
    if (method === 'DELETE') { chats.remove(id); agent.forgetChat?.(id); return sendJson(res, 200, { ok: true }); }
  }

  // -- the chat stream -----------------------------------------------------------------------------------------
  if (path === '/api/chat/stream' && method === 'POST') return chatStream(req, res);
  if (path === '/api/chat/stop' && method === 'POST') {
    const { chatId } = await readBody(req);
    running.get(String(chatId))?.abort();
    await agent.stop(String(chatId)).catch(() => {});
    return sendJson(res, 200, { ok: true });
  }
  if (path === '/api/chat/approval' && method === 'POST') {
    const b = await readBody(req);
    return sendJson(res, 200, await agent.approve({ chatId: String(b.chatId ?? ''), toolId: String(b.toolId ?? ''), decision: b.decision === 'approve' ? 'approve' : 'deny' }));
  }

  // -- agent ---------------------------------------------------------------------------------------------------
  if (path === '/api/agent/status' && method === 'GET') return sendJson(res, 200, agent.status());

  // -- skills (Skills page) --------------------------------------------------------------------------------------
  if (path === '/api/skills' && method === 'GET') {
    const list = skills.list();
    const seen = url.searchParams.get('agent') === '0' ? null : await agent.skillsSeen();
    return sendJson(res, 200, { skills: list, dirs: skills.dirs, agentSeen: seen });
  }
  if (path === '/api/skills' && method === 'POST') return sendJson(res, 201, skills.create(await readBody(req)));
  if ((m = /^\/api\/skills\/([^/]+)$/.exec(path))) {
    const id = decodeURIComponent(m[1]);
    if (method === 'GET') return sendJson(res, 200, skills.get(id));
    if (method === 'PUT') {
      const b = await readBody(req);
      if (typeof b.enabled === 'boolean' && b.name === undefined && b.description === undefined && b.body === undefined) return sendJson(res, 200, skills.setEnabled(id, b.enabled));
      const out = skills.update(id, b);
      return sendJson(res, 200, typeof b.enabled === 'boolean' ? skills.setEnabled(id, b.enabled) : out);
    }
    if (method === 'DELETE') return sendJson(res, 200, skills.remove(id));
  }

  // -- monitor (q4rt GET {base}/metrics) --------------------------------------------------------------------------
  if (path === '/api/monitor' && method === 'GET') return sendJson(res, 200, await monitor.snapshot(url.searchParams.get('connectionId') ?? settings.get().defaultConnectionId));
  if (path === '/api/monitor/experts' && method === 'GET') return sendJson(res, 200, await monitor.experts(url.searchParams.get('connectionId') ?? settings.get().defaultConnectionId));

  // -- files for previews (the agent's `present`, files in the workspace) ------------------------------------------
  if (path === '/api/file' && method === 'GET') {
    const f = readPreviewFile(url.searchParams.get('path') ?? '', { roots: [settings.get().agent.workspace, ...agent.workspaces()].filter(Boolean) });
    res.writeHead(200, { 'content-type': f.mime, 'cache-control': 'no-store', 'content-disposition': `inline; filename="${encodeURIComponent(basename(f.path))}"` });
    return res.end(f.data);
  }

  // -- usage and storage ---------------------------------------------------------------------------------------
  if (path === '/api/usage' && method === 'GET') return sendJson(res, 200, usage.summary({ days: Math.min(365, Math.max(1, Number(url.searchParams.get('days') ?? 30))) }));
  if (path === '/api/storage' && method === 'GET') return sendJson(res, 200, { dataDir: DATA, chats: chats.list().length, chatBytes: chats.bytes(), totalBytes: folderBytes(DATA), agentBytes: folderBytes(join(DATA, 'agent')) });

  throw new HttpError(404, `No route ${method} ${path}`);
}

const server = createServer((req, res) => {
  route(req, res).catch(e => {
    const status = e instanceof HttpError ? e.status : 500;
    if (status === 500) log(`error ${req.method} ${req.url}: ${e?.stack ?? e}`);
    if (!res.headersSent) sendJson(res, status, { error: e.message ?? String(e), code: e.code });
    else { try { res.end(JSON.stringify({ type: 'error', message: e.message }) + '\n'); } catch { /* closed */ } }
  });
});
server.on('error', e => { log(`cannot listen on 127.0.0.1:${PORT}: ${e.message}`); process.exit(1); });
server.listen(PORT, '127.0.0.1', () => log(`${APP_NAME} host ${APP_VERSION} on http://127.0.0.1:${PORT} (data ${DATA}, ui ${existsSync(DIST) ? DIST : 'not built'})`));

// The shell closes our stdin when it exits: stop with it (no orphaned host or agent).
if (process.env.Q4RT_WATCH_STDIN === '1') process.stdin.on('end', () => shutdown('stdin closed')).resume();
let stopping = false;
async function shutdown(why) {
  if (stopping) return; stopping = true;
  log(`stopping (${why})`);
  await agent.shutdown().catch(() => {});
  process.exit(0);
}
process.on('SIGINT', () => shutdown('SIGINT'));
process.on('SIGTERM', () => shutdown('SIGTERM'));
