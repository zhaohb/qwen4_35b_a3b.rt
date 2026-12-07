import { test } from 'node:test';
import assert from 'node:assert/strict';
import { join } from 'node:path';
import { homedir } from 'node:os';
import { dataDir } from '../server/util.mjs';
import { externalEnvironment, withoutAppImage } from '../server/external-env.mjs';
import { agentEnvironment } from '../server/agent/harness-runtime.mjs';
import { standardPreset } from '../server/agent/preset.mjs';

test('data folder per platform', () => {
  assert.equal(dataDir({ Q4RT_DATA_DIR: '/x/y' }, 'linux'), '/x/y');
  assert.equal(dataDir({ LOCALAPPDATA: 'C:\Users\me\AppData\Local' }, 'win32'), join('C:\Users\me\AppData\Local', 'Q4RTStudio'));
  assert.equal(dataDir({}, 'linux'), join(homedir(), '.local', 'share', 'Q4RTStudio'));
  assert.equal(dataDir({ XDG_DATA_HOME: '/data/me' }, 'linux'), join('/data/me', 'Q4RTStudio'));
  assert.equal(dataDir({ XDG_DATA_HOME: 'relative' }, 'linux'), join(homedir(), '.local', 'share', 'Q4RTStudio'), 'a relative XDG_DATA_HOME is ignored');
});

test('AppImage environment is removed for the agent tools, untouched elsewhere', () => {
  const plain = { PATH: '/usr/bin', HOME: '/home/u' };
  assert.deepEqual(externalEnvironment(plain), plain);
  const app = '/tmp/.mount_Q4RTabc';
  const inside = {
    APPDIR: app, APPIMAGE: '/home/u/q4rt.AppImage', OWD: '/home/u', HOME: '/home/u',
    PATH: `${app}/usr/bin:/usr/local/bin:/usr/bin`, XDG_DATA_DIRS: `${app}/usr/share:/usr/share`,
    LD_LIBRARY_PATH: `${app}/usr/lib`, GDK_PIXBUF_MODULE_FILE: `${app}/usr/lib/loaders.cache`, GTK_THEME: 'x', FONTCONFIG_FILE: '/home/u/f.conf',
  };
  const out = withoutAppImage(inside);
  assert.equal(out.PATH, '/usr/local/bin:/usr/bin');
  assert.equal(out.XDG_DATA_DIRS, '/usr/share');
  for (const k of ['APPDIR', 'APPIMAGE', 'OWD', 'LD_LIBRARY_PATH', 'GDK_PIXBUF_MODULE_FILE', 'GTK_THEME', 'FONTCONFIG_FILE']) assert.equal(out[k], undefined, k);
  const agent = agentEnvironment(inside, { DSH_HOME: '/h' });
  assert.equal(agent.PATH, '/usr/local/bin:/usr/bin');
  assert.equal(agent.XDG_DATA_DIRS, '/usr/share');
  assert.equal(agent.DSH_HOME, '/h');
});

test('shell tool by platform: bash on Linux, PowerShell on Windows', () => {
  const linux = JSON.stringify(standardPreset({ platform: 'linux' }));
  const win = JSON.stringify(standardPreset({ platform: 'win32' }));
  assert.ok(linux.includes('tool-bash') && !linux.includes('tool-pwsh'));
  assert.ok(win.includes('tool-pwsh') && !win.includes('"tool-bash"'));
  assert.ok(linux.includes('This computer runs Linux'));
});
