#!/usr/bin/env node
/**
 * Put the pinned Node runtime into app/desktop/src-tauri/resources/node (the installed app runs the host and the agent with it).
 *   node app/desktop/scripts/fetch-node.mjs [--archive <already downloaded node archive>]
 * The archive is checked against the pinned SHA-256 (from nodejs.org SHASUMS256.txt) before the binary is taken out of it.
 *   Windows x64: node-vX-win-x64.zip     -> resources/node/node.exe
 *   Linux x64:   node-vX-linux-x64.tar.xz -> resources/node/node (mode 755)
 * A cached archive is used from ~/tools/dl_node/<file> when present (or --archive, or the older --zip).
 * (Strata does the same in scripts/fetch-node.ps1 / fetch-node.sh; rewritten.)
 */
import { createHash } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { chmodSync, copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir, homedir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const VERSION = 'v26.14.0';
const PINS = {
  'win32-x64': { file: `node-${VERSION}-win-x64.zip`, sha256: '3a86e25cddbf8d669289f91130c59ba6b0d4a0f4726a5a1d85f26ea50806920c', inner: 'node.exe', out: 'node.exe' },
  'linux-x64': { file: `node-${VERSION}-linux-x64.tar.xz`, sha256: '9d71dc178e15eb59247e7acfc863b1ad501d0c8feffbec81ff775d43cfb0e8f1', inner: 'bin/node', out: 'node' },
};
const args = process.argv.slice(2);
const opt = n => { const i = args.indexOf(`--${n}`); return i >= 0 ? args[i + 1] : null; };
const key = `${process.platform}-${process.arch}`;
const pin = PINS[key];
if (!pin) { console.error(`fetch-node: no Node runtime is pinned for ${key} (pinned: ${Object.keys(PINS).join(', ')}).`); process.exit(2); }
const windows = process.platform === 'win32';
const out = join(fileURLToPath(new URL('.', import.meta.url)), '..', 'src-tauri', 'resources', 'node');
const cache = [opt('archive'), opt('zip'), join(homedir(), 'tools', 'dl_node', pin.file)].find(p => p && existsSync(p));

let archive = cache;
if (!archive) {
  const tmp = mkdtempSync(join(tmpdir(), 'q4rt-node-'));
  archive = join(tmp, pin.file);
  const res = await fetch(`https://nodejs.org/dist/${VERSION}/${pin.file}`);
  if (!res.ok) { console.error(`fetch-node: download failed (HTTP ${res.status})`); process.exit(1); }
  writeFileSync(archive, Buffer.from(await res.arrayBuffer()));
}
const sha = createHash('sha256').update(readFileSync(archive)).digest('hex');
if (sha !== pin.sha256) { console.error(`fetch-node: ${archive} has SHA-256 ${sha}, expected ${pin.sha256}`); process.exit(1); }
const work = mkdtempSync(join(tmpdir(), 'q4rt-node-x-'));
const inner = `${pin.file.replace(/\.(zip|tar\.xz)$/, '')}/${pin.inner}`;
const tar = windows ? join(process.env.SystemRoot ?? 'C:\\Windows', 'System32', 'tar.exe') : 'tar';
const r = spawnSync(tar, [windows ? '-xf' : '-xJf', archive, '-C', work, inner], { stdio: 'inherit' });
if (r.status !== 0) { console.error(`fetch-node: could not extract ${pin.inner}`); process.exit(1); }
mkdirSync(out, { recursive: true });
// one runtime per build: a Linux build must not carry a stale node.exe, a Windows build no stale `node`
rmSync(join(out, windows ? 'node' : 'node.exe'), { force: true });
copyFileSync(join(work, inner), join(out, pin.out));
if (!windows) chmodSync(join(out, pin.out), 0o755);
writeFileSync(join(out, 'NODE.json'), JSON.stringify({ version: VERSION, platform: key, file: pin.file, sha256: pin.sha256 }, null, 2));
rmSync(work, { recursive: true, force: true });
console.log(`fetch-node: ${VERSION} ${pin.out} (${key}) -> ${out}`);
