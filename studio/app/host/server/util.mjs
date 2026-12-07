/** Small helpers shared by the host modules. No dependencies. */
import { mkdirSync, renameSync, writeFileSync, existsSync, readFileSync } from 'node:fs';
import { dirname, isAbsolute, join } from 'node:path';
import { homedir } from 'node:os';
import { randomUUID } from 'node:crypto';

export const APP_NAME = 'Q4RT Studio';
export const APP_VERSION = '0.1.0';

/**
 * Where the host keeps its data: Q4RT_DATA_DIR, else
 *   Windows: %LOCALAPPDATA%\Q4RTStudio
 *   Linux:   $XDG_DATA_HOME/Q4RTStudio (default ~/.local/share/Q4RTStudio)
 *   other:   ~/.q4rt-studio
 */
export function dataDir(env = process.env, platform = process.platform) {
  if (env.Q4RT_DATA_DIR) return env.Q4RT_DATA_DIR;
  if (platform === 'win32' && env.LOCALAPPDATA) return join(env.LOCALAPPDATA, 'Q4RTStudio');
  if (platform === 'linux') {
    const xdg = env.XDG_DATA_HOME && isAbsolute(env.XDG_DATA_HOME) ? env.XDG_DATA_HOME : join(homedir(), '.local', 'share');
    return join(xdg, 'Q4RTStudio');
  }
  return join(homedir(), '.q4rt-studio');
}

/** Write a file atomically (temp file + rename), creating the folder. */
export function writeAtomic(file, text, mode = 0o600) {
  mkdirSync(dirname(file), { recursive: true });
  const temp = `${file}.${randomUUID()}.tmp`;
  writeFileSync(temp, text, { mode });
  renameSync(temp, file);
}

export function readJson(file, fallback) {
  if (!existsSync(file)) return fallback;
  try { return JSON.parse(readFileSync(file, 'utf8')); } catch { return fallback; }
}

export function sendJson(res, status, body) {
  const text = JSON.stringify(body);
  res.writeHead(status, { 'content-type': 'application/json; charset=utf-8', 'cache-control': 'no-store' });
  res.end(text);
}

export class HttpError extends Error {
  constructor(status, message, code = undefined) { super(message); this.status = status; this.code = code; }
}

/** Read a JSON request body (limit in bytes). */
export function readBody(req, limit = 64 * 1024 * 1024) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    req.on('data', c => {
      size += c.length;
      if (size > limit) { reject(new HttpError(413, 'The request is too large.')); req.destroy(); return; }
      chunks.push(c);
    });
    req.on('end', () => {
      const text = Buffer.concat(chunks).toString('utf8');
      if (!text) return resolve({});
      try { resolve(JSON.parse(text)); } catch { reject(new HttpError(400, 'The request body is not valid JSON.')); }
    });
    req.on('error', reject);
  });
}

export const clip = (value, max) => { const t = String(value ?? ''); return t.length > max ? `${t.slice(0, max - 1)}…` : t; };
