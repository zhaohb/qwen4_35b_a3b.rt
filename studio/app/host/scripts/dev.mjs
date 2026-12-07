#!/usr/bin/env node
/** Browser mode for development: the host on 47811 and Vite on 5173 (which proxies /api to the host). Ctrl+C stops both. */
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';

const root = fileURLToPath(new URL('..', import.meta.url));
const kids = [];
const run = (name, cmd, args) => {
  const child = spawn(cmd, args, { cwd: root, stdio: 'inherit', shell: process.platform === 'win32' && cmd !== process.execPath });
  child.on('exit', code => { console.log(`[dev] ${name} exited (${code})`); for (const k of kids) if (k !== child) k.kill(); process.exit(code ?? 0); });
  kids.push(child);
};
run('host', process.execPath, [join(root, 'server', 'index.mjs'), '--port', process.env.Q4RT_PORT ?? '47811']);
run('vite', 'npx', ['vite']);
console.log('[dev] open http://127.0.0.1:5173/');
process.on('SIGINT', () => { for (const k of kids) k.kill(); process.exit(0); });
