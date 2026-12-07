// Ported from Strata app/host/server/agent/harness-runtime.mjs (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors). See THIRD_PARTY.md.
// Changes: npm layout lookup (Q4RT_HARNESS_DIR, vendor/harness), inline PowerShell UTF-8 helper (Windows only).
// Linux: the AppImage environment is cleaned for the agent's tools (../external-env.mjs, ported too).
// Q4RT change: the proxy variables are kept (web_fetch behind a corporate proxy); the bridge adds model-server hosts to NO_PROXY.
/**
 * Locates and runs the pinned DeepSeek Harness (`dsh`) for the web profile (Q4RT Studio port).
 *
 * The Harness is a separate component, not part of the host: it is found through `STRATA_HARNESS_DIR`
 * (or `<components>/harness`), checked for the files a run needs, and started with the Strata profile
 * on a loopback port the OS picks. Nothing here downloads or installs anything.
 *
 * One process, one gateway, many sessions: every chat is a Harness session inside it, and cancelling
 * one chat never touches the process. Stopping the process is a lifecycle act (shutdown, or a model
 * route change while idle), never a way to implement Stop.
 */
import { spawn, spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { externalEnvironment } from '../external-env.mjs';

const utf8Script = script => `[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; ${script}`;
/** The repo's staged Harness (app/desktop/scripts/stage-harness.mjs writes it), used in a source/dev run. */
const REPO_HARNESS = fileURLToPath(new URL('../../../../vendor/harness', import.meta.url));

const URL_PATTERN = /http:\/\/127\.0\.0\.1:(\d+)\/\?token=([A-Za-z0-9_-]+)/;

/** Environment names that carry ambient credentials and must not reach the agent unless named. */
const SECRET_NAME = /(KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH)/i;
/** Names the agent and its shell tools need to behave like a normal user process. */
const KEEP = /^(PATH|PATHEXT|SYSTEMROOT|WINDIR|COMSPEC|TEMP|TMP|TMPDIR|HOME|USERPROFILE|HOMEDRIVE|HOMEPATH|APPDATA|LOCALAPPDATA|PROGRAMDATA|PROGRAMFILES(\(X86\))?|PROGRAMW6432|COMMONPROGRAMFILES(\(X86\))?|USERNAME|USERDOMAIN|COMPUTERNAME|OS|PROCESSOR_ARCHITECTURE|NUMBER_OF_PROCESSORS|LANG|LC_ALL|TERM|SHELL|USER|LOGNAME|XDG_.*|SYSTEMDRIVE|PSMODULEPATH|HTTP_PROXY|HTTPS_PROXY|ALL_PROXY|NO_PROXY)$/i;

/** The environment the agent gets: a filtered copy of the host's, plus exactly the names passed in `extra`. */
export function agentEnvironment(base = process.env, extra = {}) {
  const out = {};
  // The shell and tools the assistant runs for the person are the person's own programs: they get the environment the AppImage was
  // started from, never the AppImage's bundled libraries and GTK/GIO settings (external-env.mjs). Outside an AppImage this is `base`.
  for (const [k, v] of Object.entries(externalEnvironment(base))) {
    if (v === undefined || !KEEP.test(k) || SECRET_NAME.test(k)) continue;
    out[k] = v;
  }
  // DSH_PERMISSION_MODE is the composition default for a session no chat mode has touched (a child agent, a
  // seeded session): the strictest sandbox, which matches the Manual preset, never the Harness's wider default.
  return { ...out, DSH_TELEMETRY_DISABLED: '1', DSH_PERMISSION_MODE: 'read-only', NODE_USE_SYSTEM_CA: '1', ...extra };
}

/**
 * Find a usable Harness. Returns `{ ok:true, dir, bin, version }` or `{ ok:false, reason }`; the reason
 * is user-readable because it becomes the capability state shown in the app.
 */
export function resolveHarness({ env = process.env, bundledDir = null } = {}) {
  // Order: an explicit folder (Q4RT_HARNESS_DIR; the Tauri shell sets it to <install>/harness), then the repo's staged copy.
  const candidates = [env.Q4RT_HARNESS_DIR, bundledDir, REPO_HARNESS].filter(Boolean);
  for (const dir of candidates.map(c => resolve(c))) {
    // npm layout (our staging): <dir>/node_modules/@deepseek-ai/dsh/lib/bin.js; a pruned production copy: <dir>/lib/bin.js
    const npm = join(dir, 'node_modules', '@deepseek-ai', 'dsh');
    const pkgDir = existsSync(join(npm, 'lib', 'bin.js')) ? npm : dir;
    const bin = join(pkgDir, 'lib', 'bin.js');
    if (!existsSync(bin)) continue;
    let version = null;
    try { version = JSON.parse(readFileSync(join(pkgDir, 'package.json'), 'utf8')).version ?? null; } catch { /* version is informational */ }
    return { ok: true, dir, bin, version };
  }
  return { ok: false, reason: `The agent component (DeepSeek Harness) was not found at ${candidates.join(' or ')}. Run: node app/desktop/scripts/stage-harness.mjs` };
}

export class HarnessProcess {
  #child = null;
  /** @type {{baseUrl:string, token:string, port:number}|null} */
  info = null;
  exited = null;
  #onExit;

  constructor({ harness, home, patchFile, cwd, env = {}, nodePath = process.execPath, logFile = null, pidFile = null, onExit = () => {} }) {
    Object.assign(this, { harness, home, patchFile, cwd, extraEnv: env, nodePath, logFile, pidFile });
    this.#onExit = onExit;
  }

  get pid() { return this.#child?.pid ?? null; }
  get running() { return this.#child !== null && this.exited === null; }

  /** Start the agent and resolve with its loopback URL and launch token. */
  async start({ timeoutMs = 120_000 } = {}) {
    mkdirSync(this.home, { recursive: true });
    mkdirSync(this.cwd, { recursive: true });
    const args = [this.harness.bin, '--profile', 'web', '--patch', this.patchFile, '--port', '0', '--no-open'];
    const child = spawn(this.nodePath, args, {
      cwd: this.cwd, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'],
      env: agentEnvironment(process.env, { ...this.extraEnv, DSH_HOME: this.home }),
    });
    this.#child = child;
    let text = '';
    const log = [];
    const keep = chunk => { log.push(chunk.toString()); if (log.length > 200) log.shift(); };
    child.on('exit', (code, signal) => {
      this.exited = { code, signal };
      if (this.logFile) { try { writeFileSync(this.logFile, redact(log.join(''), Object.values(this.extraEnv))); } catch { /* best effort */ } }
      this.#onExit(this.exited);
    });
    child.stderr.on('data', keep);
    const info = await new Promise((resolveInfo, reject) => {
      const timer = setTimeout(() => reject(new Error(`the agent did not print its address within ${Math.round(timeoutMs / 1000)}s`)), timeoutMs);
      const onData = chunk => {
        keep(chunk);
        text += chunk.toString();
        const m = URL_PATTERN.exec(text);
        if (m) {
          clearTimeout(timer);
          // The address is out: the rest of the agent's life streams its log to stdout, and nothing here reads it. Without
          // this the string and the regex grew with the whole uptime of one long session (the app's memory climbed until WebView2 OOMed).
          child.stdout.removeListener('data', onData);
          child.stdout?.resume?.();
          text = '';
          resolveInfo({ port: Number(m[1]), token: m[2], baseUrl: `http://127.0.0.1:${m[1]}` });
        } else if (text.length > 64 * 1024) {
          text = text.slice(-8 * 1024);   // a stray address can only be near the end of what came so far
        }
      };
      child.stdout.on('data', onData);
      child.on('exit', code => { clearTimeout(timer); reject(new Error(`the agent exited during start (code ${code}): ${redact(log.join('').slice(-600), Object.values(this.extraEnv))}`)); });
      child.on('error', e => { clearTimeout(timer); reject(e); });
    }).catch(async error => { await this.stop(); throw error; });
    this.info = info;
    if (this.pidFile) { try { writeFileSync(this.pidFile, JSON.stringify({ pid: child.pid, at: new Date().toISOString() })); } catch { /* the record is a courtesy */ } }
    return info;
  }

  /** Stop this process and its children. Only ever touches the PID this object started. */
  async stop({ graceMs = 3000 } = {}) {
    const child = this.#child;
    if (!child || this.exited) return;
    const done = new Promise(r => child.once('exit', r));
    if (process.platform === 'win32') {
      // /T takes the shells and PTYs the agent started; /PID is this child only.
      taskkillTree(child.pid);
    } else {
      child.kill('SIGTERM');
      setTimeout(() => { if (!this.exited) child.kill('SIGKILL'); }, graceMs).unref();
    }
    await Promise.race([done, new Promise(r => setTimeout(r, graceMs + 2000))]);
    if (this.pidFile) rmSync(this.pidFile, { force: true });
  }
}

/** The command line of a running process, or null. Used only to confirm a recorded PID is still our agent. */
function commandLineOf(pid) {
  if (!Number.isInteger(pid) || pid <= 0) return null;
  if (process.platform === 'win32') {
    const r = spawnSync('powershell', ['-NoProfile', '-NonInteractive', '-Command', utf8Script(`(Get-CimInstance Win32_Process -Filter "ProcessId=${pid}").CommandLine`)], { encoding: 'utf8', windowsHide: true, timeout: 15000 });
    return r.status === 0 && r.stdout.trim() ? r.stdout.trim() : null;
  }
  const r = spawnSync('ps', ['-p', String(pid), '-o', 'args='], { encoding: 'utf8' });
  return r.status === 0 && r.stdout.trim() ? r.stdout.trim() : null;
}

/**
 * A host that died without stopping its agent leaves the agent running, still holding its sessions'
 * writer locks, so the next start could not resume a chat. The agent records its PID; at the next start
 * a recorded PID is stopped only when it is still a `dsh` web launch (never a reused PID).
 */
export function stopStaleAgent(pidFile) {
  if (!existsSync(pidFile)) return null;
  let pid = null;
  try { pid = Number(JSON.parse(readFileSync(pidFile, 'utf8')).pid); } catch { /* unreadable record */ }
  rmSync(pidFile, { force: true });
  const cmd = commandLineOf(pid);
  if (!cmd || !/lib[\\/]bin\.js/.test(cmd) || !/--profile web/.test(cmd)) return null;
  if (process.platform === 'win32') taskkillTree(pid);
  else { try { process.kill(pid, 'SIGTERM'); } catch { /* already gone */ } }
  return pid;
}

/** How long a taskkill may take. spawnSync blocks the host's whole event loop (every timer and every HTTP call) until the program returns, so it must have an end. */
export const TASKKILL_TIMEOUT_MS = 10_000;

/**
 * Windows: end a process and its children (`taskkill /PID <pid> /T /F`, that PID's tree only). Bounded by TASKKILL_TIMEOUT_MS: a taskkill that stalls (a process the
 * system cannot end, a machine out of memory) used to freeze the host for as long as it stalled. `run` is injectable for tests.
 */
export function taskkillTree(pid, run = spawnSync) {
  return run('taskkill', ['/PID', String(pid), '/T', '/F'], { windowsHide: true, stdio: 'ignore', timeout: TASKKILL_TIMEOUT_MS });
}

/** Remove any occurrence of a secret value from text bound for a log. */
export function redact(text, secrets) {
  let out = String(text);
  for (const s of secrets) if (typeof s === 'string' && s.length >= 6) out = out.split(s).join('[redacted]');
  return out.replace(/token=[A-Za-z0-9_-]+/g, 'token=[redacted]');
}
