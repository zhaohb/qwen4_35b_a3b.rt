#!/usr/bin/env node
/**
 * Stage the pinned DeepSeek Harness (dsh, MIT) for Q4RT Studio.
 *
 *   node app/desktop/scripts/stage-harness.mjs              install vendor/harness from the committed lockfile and verify it
 *   node app/desktop/scripts/stage-harness.mjs --check      verify an existing vendor/harness only
 *   node app/desktop/scripts/stage-harness.mjs --resources  also copy a pruned copy to app/desktop/src-tauri/resources/harness (installer)
 *
 * The idea of Strata's app/desktop/scripts/stage-harness.mjs (MIT), rewritten for the npm registry package instead of a pnpm source
 * checkout: the pin (app/desktop/harness-pin.json) names the version and the sha512 integrity of the @deepseek-ai/dsh tarball; the
 * committed vendor/harness/package-lock.json pins every dependency by integrity, and `npm ci` refuses a tarball that does not match.
 * Install scripts are never run (--ignore-scripts): the ones in the tree only check for prebuilt binaries that the packages ship.
 * Nothing downloaded is executed by this script.
 */
import { spawnSync } from 'node:child_process';
import { cpSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { join, relative, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const args = process.argv.slice(2);
const here = fileURLToPath(new URL('.', import.meta.url));
const repo = join(here, '..', '..', '..');
const stage = join(repo, 'vendor', 'harness');
const pin = JSON.parse(readFileSync(join(here, '..', 'harness-pin.json'), 'utf8'));
const fail = msg => { console.error(`stage-harness: ${msg}`); process.exit(1); };

// 1. the lockfile must name exactly the pinned package
const lock = JSON.parse(readFileSync(join(stage, 'package-lock.json'), 'utf8'));
const locked = lock.packages?.[`node_modules/${pin.package}`];
if (!locked) fail(`${pin.package} is not in vendor/harness/package-lock.json`);
if (locked.version !== pin.version) fail(`lockfile has ${pin.package}@${locked.version}, the pin says ${pin.version}`);
if (locked.integrity !== pin.integrity) fail(`lockfile integrity ${locked.integrity} differs from the pin ${pin.integrity}`);
const manifest = JSON.parse(readFileSync(join(stage, 'package.json'), 'utf8'));
if (manifest.dependencies?.[pin.package] !== pin.version) fail(`vendor/harness/package.json must depend on ${pin.package}@${pin.version} exactly`);

// 2. install from the lockfile (npm ci verifies every tarball against its integrity)
if (!args.includes('--check')) {
  const npm = process.platform === 'win32' ? 'npm.cmd' : 'npm';
  const r = spawnSync(npm, ['ci', '--ignore-scripts', '--no-audit', '--no-fund'], { cwd: stage, stdio: 'inherit', shell: process.platform === 'win32' });
  if (r.status !== 0) fail('npm ci failed');
}

// 3. what is installed is what is pinned
const installedPkg = join(stage, 'node_modules', ...pin.package.split('/'), 'package.json');
if (!existsSync(installedPkg)) fail('the Harness is not installed (run without --check)');
const installed = JSON.parse(readFileSync(installedPkg, 'utf8'));
if (installed.version !== pin.version) fail(`installed ${installed.version}, pinned ${pin.version}`);
const bin = join(stage, 'node_modules', ...pin.package.split('/'), 'lib', 'bin.js');
if (!existsSync(bin)) fail('lib/bin.js is missing');
const bundle = { package: pin.package, version: pin.version, integrity: pin.integrity, upstreamCommit: pin.upstreamCommit, stagedAt: new Date().toISOString(), node: process.version, platform: `${process.platform}-${process.arch}` };
writeFileSync(join(stage, 'BUNDLE.json'), JSON.stringify(bundle, null, 2));
console.log(`stage-harness: ${pin.package}@${pin.version} verified in ${relative(repo, stage)}`);

// 4. the installer copy: the same tree without other systems' binaries and the parts the app does not use
if (args.includes('--resources')) {
  const out = join(here, '..', 'src-tauri', 'resources', 'harness');
  rmSync(out, { recursive: true, force: true });
  mkdirSync(out, { recursive: true });
  const os = { win32: 'win32', darwin: 'darwin', linux: 'linux' }[process.platform];
  const otherOs = /(^|[\\/-])(darwin|linux|freebsd|openbsd|android|sunos|win32)(?=[-_.\\/]|$)/;
  // Strata prunes the same two: the LibreOffice document converter and the speech engine (office-to-pdf is disabled in the profile).
  const unused = [`${sep}libreoffice-kit-`, `${sep}sherpa-onnx-`];
  const ARCHES = ['x64', 'arm64', 'arm', 'ia32', 'x32', 'ppc64', 's390x', 'riscv64', 'loong64', 'mips64el'];
  const notThisLinux = name => {
    if (/^musl([-_]|$)|linuxmusl/.test(name)) return true;
    const arch = /(?:^|[-_])linux[-_]([a-z0-9]+)/.exec(name)?.[1];
    return !!arch && ARCHES.includes(arch) && arch !== process.arch;
  };
  let skipped = 0;
  cpSync(stage, out, {
    recursive: true,
    filter: src => {
      const rel = relative(stage, src);
      if (!rel) return true;
      if (rel.endsWith('.map') || rel.endsWith('.d.ts') || rel.endsWith('.d.mts')) { skipped++; return false; }
      if (unused.some(u => (sep + rel).includes(u))) { skipped++; return false; }
      const parts = rel.split(sep);
      const name = parts.at(-1);
      // a folder named for another operating system (prebuilds/linux-x64, @img/sharp-darwin-arm64, @koromix/koffi-linux-x64, ...);
      // never the Harness's own JS packages: dsh-subprocess-local imports @deepseek-ai/dsh-win32-process on every OS, and without
      // it subprocess / sandbox / shell never start on Linux (the agent fails with "waiting for shell")
      const m = otherOs.exec(name);
      const harnessJs = parts.at(-2) === '@deepseek-ai' && name.startsWith('dsh-');
      if (m && m[2] !== os && parts.includes('node_modules') && !harnessJs) { skipped++; return false; }
      // Linux: only binaries for this machine (glibc, this CPU). linuxdeploy, which builds the AppImage, runs `ldd` on every ELF file in
      // the bundle and stops at a musl or foreign-CPU one (node-pty prebuilds/linux-arm64, koffi musl_x64, the system addon's bin/musl).
      if (os === 'linux' && parts.includes('node_modules') && notThisLinux(name)) { skipped++; return false; }
      return true;
    },
  });
  writeFileSync(join(out, 'BUNDLE.json'), JSON.stringify({ ...bundle, pruned: skipped }, null, 2));
  console.log(`stage-harness: installer copy in ${relative(repo, out)} (${skipped} paths left out)`);
}
