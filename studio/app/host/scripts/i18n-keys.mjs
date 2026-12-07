#!/usr/bin/env node
/** List the interface strings (t('...') calls, label/hint/name fields of the static tables) and report those missing in zh.ts. */
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('../src', import.meta.url));
const files = [];
const walk = d => { for (const n of readdirSync(d)) { const p = join(d, n); if (statSync(p).isDirectory()) walk(p); else if (/\.tsx?$/.test(n)) files.push(p); } };
walk(root);
const keys = new Set();
const re = /\bt\(\s*'((?:[^'\\]|\\.)*)'/g;
const reTable = /\b(?:label|hint|name|about):\s*'((?:[^'\\]|\\.)*)'/g;
const unescape = s => s.replace(/\\'/g, "'").replace(/\\\\/g, '\\');
for (const f of files) {
  const s = readFileSync(f, 'utf8');
  for (const m of s.matchAll(re)) keys.add(unescape(m[1]));
  if (/Composer|Sampling|Sidebar/.test(f)) for (const m of s.matchAll(reTable)) keys.add(unescape(m[1]));
}
// server-side strings shown through t(): tool groups, status lines, tool verbs, errors
for (const extra of process.argv.slice(2)) for (const line of readFileSync(extra, 'utf8').split('\n')) if (line.trim()) keys.add(line.trim());
const zh = JSON.parse(readFileSync(join(root, 'i18n', 'zh.json'), 'utf8'));
const missing = [...keys].filter(k => !(k in zh));
console.log(JSON.stringify(missing, null, 1));
console.error(`${keys.size} keys, ${missing.length} missing`);
