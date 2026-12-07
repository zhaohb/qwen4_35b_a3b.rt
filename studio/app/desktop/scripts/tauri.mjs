#!/usr/bin/env node
/**
 * Run the Tauri CLI with a Rust toolchain that can link on this PC.
 * MSVC (Visual Studio Build Tools + Windows SDK) is Tauri's default on Windows. When it is not installed, the GNU toolchain
 * (rustup `stable-x86_64-pc-windows-gnu`, with its self-contained linker, plus a MinGW `windres` on PATH) is used instead.
 * Q4RT_TOOLCHAIN=msvc|gnu forces one. On Linux the Tauri CLI runs as is (targets: tauri.linux.conf.json -> AppImage + deb).
 *   node scripts/tauri.mjs dev | build [...]
 */
import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { delimiter, join } from 'node:path';

const env = { ...process.env };
if (process.platform === 'win32' && !env.RUSTUP_TOOLCHAIN) {
  const vswhere = join(env['ProgramFiles(x86)'] ?? 'C:\Program Files (x86)', 'Microsoft Visual Studio', 'Installer', 'vswhere.exe');
  const want = env.Q4RT_TOOLCHAIN ?? (existsSync(vswhere) ? 'msvc' : 'gnu');
  if (want === 'gnu') { env.RUSTUP_TOOLCHAIN = 'stable-x86_64-pc-windows-gnu'; console.log('[tauri] MSVC Build Tools not found: using the GNU Rust toolchain'); }
}
const cargoBin = join(env.USERPROFILE ?? env.HOME ?? '', '.cargo', 'bin');
if (existsSync(cargoBin) && !(env.PATH ?? env.Path ?? '').includes(cargoBin)) env.PATH = `${cargoBin}${delimiter}${env.PATH ?? env.Path}`;
// Linux: linuxdeploy (the AppImage step) is itself an AppImage; in a container or on a system without FUSE 2 it must unpack itself.
if (process.platform === 'linux' && !env.APPIMAGE_EXTRACT_AND_RUN) env.APPIMAGE_EXTRACT_AND_RUN = '1';
// Linux: linuxdeploy runs `ldd` on every ELF file in the bundle and aborts when ldd fails, which it does for a fully static program (the
// Harness's landlock-run sandbox helper: "not a dynamic executable"). For the build only, `ldd` on PATH is a shim that answers
// "statically linked" for those; everything linuxdeploy changes in node/ and harness/ is put back by repack-appimage.sh afterwards.
if (process.platform === 'linux' && process.argv[2] === 'build') {
  const shim = mkdtempSync(join(tmpdir(), 'q4rt-ldd-'));
  writeFileSync(join(shim, 'ldd'), [
    '#!/bin/sh',
    'out=$(/usr/bin/ldd "$@" 2>&1); code=$?',
    'if [ $code -ne 0 ] && printf %s "$out" | grep -q "not a dynamic executable"; then echo "        statically linked"; exit 0; fi',
    '[ -n "$out" ] && printf "%s\\n" "$out"; exit $code',
    '',
  ].join('\n'), { mode: 0o755 });
  env.PATH = `${shim}${delimiter}${env.PATH}`;
}
// Tauri copies the resources into target/release/ and never removes a file that is gone from resources/: a pruned or replaced file
// (a different Harness pin, a Linux build's musl binaries) would still be bundled. Start each build from fresh copies.
if (process.argv[2] === 'build') {
  const release = join(fileURLToPath(new URL('.', import.meta.url)), '..', 'src-tauri', 'target', 'release');
  for (const d of ['harness', 'node', 'host']) rmSync(join(release, d), { recursive: true, force: true });
  // Linux: the AppImage is made from a deb-style tree (bundle/appimage_deb) and an AppDir, both kept between builds as well
  if (process.platform === 'linux') for (const d of [['appimage', 'Q4RT Studio.AppDir'], ['appimage_deb'], ['deb']]) rmSync(join(release, 'bundle', ...d), { recursive: true, force: true });
}
const r = spawnSync(process.platform === 'win32' ? 'npx.cmd' : 'npx', ['tauri', ...process.argv.slice(2)], { stdio: 'inherit', env, shell: process.platform === 'win32' });
if (r.status !== 0) process.exit(r.status ?? 1);
// Linux build: linuxdeploy rewrote the bundled node/harness binaries inside the AppImage; put the staged bytes back (repack-appimage.sh).
if (process.platform === 'linux' && process.argv[2] === 'build') {
  const dir = join(fileURLToPath(new URL('.', import.meta.url)), '..', 'src-tauri', 'target', 'release', 'bundle', 'appimage');
  for (const f of existsSync(dir) ? readdirSync(dir).filter(n => n.endsWith('.AppImage')) : []) {
    const p = spawnSync('sh', [join(fileURLToPath(new URL('.', import.meta.url)), 'repack-appimage.sh'), join(dir, f)], { stdio: 'inherit', env });
    if (p.status !== 0) process.exit(p.status ?? 1);
  }
}
process.exit(0);
