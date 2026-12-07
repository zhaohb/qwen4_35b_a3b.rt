#!/usr/bin/env node
/**
 * Drive the UI in a real browser (system Edge/Chrome via playwright-core from app/host) and take screenshots.
 *   node tools/ui-smoke.mjs <url> <outDir> [script] [message]
 * env: SMOKE_CONN=<connection name>, SMOKE_FILES=<files to attach in chat/agent scripts>, SMOKE_MONITOR_MS, SMOKE_SKILL_AGENT=1
 * script: chat (default) | agent-manual | agent-plan | agent-bypass | two-chats | attach | settings | usage | engine | monitor | skills
 *   monitor: opens the Monitor panel for a few seconds and prints slots / queue / tok/s (or the "no metrics endpoint" notice).
 *   skills:  lists skills, views one, creates "Smoke skill", switches it off and on, edits it; with SMOKE_SKILL_AGENT=1 an agent chat
 *            (Bypass) then loads it through the skill tool (the mock's [[tool:skill ...]] script) and the page shows "agent sees it";
 *            finally the skill is deleted.
 */
import { createRequire } from 'node:module';
import { accessSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';

const require = createRequire(new URL('../app/host/package.json', import.meta.url));
const { chromium } = require('playwright-core');

const [url = 'http://127.0.0.1:47899/', out = 'shots', script = 'chat', message = 'Hello q4rt'] = process.argv.slice(2);
mkdirSync(out, { recursive: true });
const exe = ['C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe', 'C:/Program Files/Google/Chrome/Application/chrome.exe']
  .find(p => { try { accessSync(p); return true; } catch { return false; } });
const browser = await chromium.launch({ executablePath: exe, headless: true });
const page = await browser.newPage({ viewport: { width: 1400, height: 900 } });
const logs = [];
page.on('console', m => logs.push(`[${m.type()}] ${m.text()}`));
page.on('pageerror', e => logs.push(`[pageerror] ${e.message}`));
await page.goto(url);
await page.waitForSelector('.composer textarea', { timeout: 15000 });
/** SMOKE_CONN=<connection name>: put the open chat on the first model of that connection. */
const pick = async () => {
  const name = process.env.SMOKE_CONN;
  if (!name) return;
  await page.click('.picker-button');
  await page.locator('.menu-group', { has: page.locator('.menu-group-head', { hasText: name }) }).locator('.menu-item').first().click();
};
const shot = name => page.screenshot({ path: join(out, `${name}.png`) });
try {
  if (script === 'chat' || script.startsWith('agent')) {
    await page.click('.new-chat'); await pick();
    const mode = { 'agent-manual': 'manual', 'agent-plan': 'plan', 'agent-bypass': 'bypass' }[script];
    if (mode) await page.selectOption('.composer-bar select', mode);
    // SMOKE_FILES=a.png,b.csv: attach these files to the message (pictures go as image parts)
    if (process.env.SMOKE_FILES) { const files = process.env.SMOKE_FILES.split(','); await page.setInputFiles('.composer input[type=file]', files); await page.waitForSelector(`.attachments.pending .chip >> nth=${files.length - 1}`); }
    await page.fill('.composer textarea', message);
    await page.keyboard.press('Enter');
    if (script === 'agent-manual') {
      // approve every request until the turn ends
      let n = 0;
      for (;;) {
        const hit = await Promise.race([
          page.waitForSelector('.toolcard.state-proposed', { timeout: 300000 }).then(() => 'ask'),
          page.waitForSelector('.send', { timeout: 300000 }).then(() => 'done'),
        ]);
        if (hit === 'done') break;
        if (n++ === 0) await shot('agent-approval');
        console.log('APPROVE:', (await page.locator('.toolcard.state-proposed').first().innerText()).replace(/\s+/g, ' ').slice(0, 160));
        await page.click('.toolcard.state-proposed button.primary');
        await page.waitForTimeout(500);
      }
    }
    await page.waitForSelector('.send', { timeout: 300000 });
    await page.waitForTimeout(300);
    await shot(script);
    console.log('STATUS:', await page.textContent('.statusline'));
    console.log('LAST:', (await page.locator('.msg.assistant').last().innerText()).slice(0, 1500));
  } else if (script === 'two-chats') {
    // two chats streaming at the same time; each must get its own complete reply
    await page.click('.new-chat'); await pick();
    await page.fill('.composer textarea', `${message} (chat A)`);
    await page.keyboard.press('Enter');
    await page.waitForSelector('.stop');
    await page.click('.new-chat'); await pick();
    await page.fill('.composer textarea', `${message} (chat B)`);
    await page.keyboard.press('Enter');
    await page.waitForSelector('.stop');
    await shot('two-chats-running');
    console.log('LIVE DOTS:', await page.locator('.chat-item .dot.live').count());
    await page.waitForSelector('.send', { timeout: 300000 });
    console.log('B:', (await page.locator('.msg.assistant').last().innerText()).slice(0, 200).replace(/\n/g, ' '));
    await page.locator('.chat-item').nth(1).click();
    await page.waitForSelector('.send', { timeout: 300000 });
    await page.waitForTimeout(300);
    console.log('A:', (await page.locator('.msg.assistant').last().innerText()).slice(0, 200).replace(/\n/g, ' '));
    await shot('two-chats-done');
  } else if (script === 'attach') {
    // a picture, a table and a PDF: sent with the message, then opened in the preview panel
    const { writeFileSync } = await import('node:fs');
    const csv = join(out, 'sample.csv');
    writeFileSync(csv, 'model,tok/s,ttft\n"Qwen4 Int4",45,0.9\n"Qwen4 MXFP8",38,1.1\n');
    const other = await browser.newPage();
    await other.setContent('<h1>Q4RT report</h1><p>Decode 45 tok/s.</p>');
    const pdf = join(out, 'sample.pdf');
    await other.pdf({ path: pdf });
    await other.close();
    await page.click('.new-chat');
    await page.setInputFiles('.composer input[type=file]', [message, csv, pdf]);
    await page.waitForSelector('.attachments.pending .chip >> nth=2');
    await page.fill('.composer textarea', 'What is in these files?');
    await shot('attach-pending');
    await page.keyboard.press('Enter');
    await page.waitForSelector('.send', { timeout: 120000 });
    await page.waitForTimeout(300);
    console.log('LAST:', (await page.locator('.msg.assistant').last().innerText()).slice(0, 600));
    await page.click('.msg.user .chip >> text=sample.csv');
    await page.waitForSelector('.preview-table');
    await shot('preview-table');
    await page.click('.msg.user .chip >> text=sample.pdf');
    await page.waitForSelector('.pdf-page', { timeout: 30000 });
    await page.waitForTimeout(500);
    await shot('preview-pdf');
    await page.click('.msg.assistant .codebar button >> nth=0').catch(() => {});
  } else if (script === 'settings') {
    await page.click('.sidebar-footer .btn-settings');
    for (const [i, tab] of ['General', 'Models', 'Sampling', 'Tools', 'MCP', 'Storage'].entries()) {
      await page.click(`.tabs button >> nth=${i}`); await page.waitForTimeout(400); await shot(`settings-${tab}`);
    }
  } else if (script === 'usage') {
    await page.click('.sidebar-footer .btn-usage'); await page.waitForTimeout(800); await shot('usage');
  } else if (script === 'engine') {
    await page.click('.engine-pill'); await page.waitForTimeout(1500); await shot('engine');
  } else if (script === 'monitor') {
    if (process.env.SMOKE_CONN) { await page.click('.new-chat'); await pick(); }
    await page.click('.sidebar-footer .btn-monitor');
    await page.waitForSelector('.modal.monitor .client-metrics');
    await page.waitForTimeout(Number(process.env.SMOKE_MONITOR_MS ?? 5000));
    await shot('monitor');
    const notice = await page.locator('.monitor-notice').textContent().catch(() => null);
    if (notice) console.log('NOTICE:', notice);
    if (await page.locator('.slots').count()) {
      console.log('SLOTS:', (await page.locator('.slot').evaluateAll(els => els.map(e => `${e.dataset.state}${e.querySelector('.slot-big')?.textContent ?? ''}`))).join(' | '));
      console.log('BUSY:', await page.textContent('.busy-count'), 'QUEUE:', await page.textContent('.queue-count'), 'TOK/S:', await page.textContent('.tok-now'));
      console.log('SPARK:', await page.textContent('.spark-tps .spark-now'), '/', await page.textContent('.spark-step .spark-now'));
      await page.hover('.spark-tps .spark-plot', { position: { x: 200, y: 20 } });
      console.log('HOVER:', await page.textContent('.spark-tps .spark-readout'));
      await shot('monitor-hover');
    }
    console.log('LIVE:', await page.textContent('.live-chip'));
  } else if (script === 'skills') {
    const rows = () => page.locator('.skill-row').evaluateAll(els => els.map(e => `${e.dataset.id}${e.querySelector('[role=switch]')?.getAttribute('aria-checked') === 'false' ? ' (off)' : ''}${e.querySelector('.ok-tag') ? ' [agent sees it]' : ''}`));
    await page.click('.sidebar-footer .btn-skills');
    await page.waitForSelector('.skill-row');
    await page.waitForTimeout(300);
    await shot('skills-list');
    console.log('SKILLS:', (await rows()).join(', '));
    console.log('AGENT:', await page.textContent('.skills-agent'));
    await page.click('.skill-group[data-source=bundled] .view-skill >> nth=0');
    await page.waitForSelector('.skill-text');
    console.log('VIEW:', (await page.textContent('.skill-text')).slice(0, 120).replace(/\n/g, ' / '));
    await shot('skills-view');
    await page.click('.skill-view .x');
    // create
    await page.click('.new-skill');
    await page.fill('.skill-name', 'Smoke skill');
    await page.fill('.skill-desc', 'Use when someone asks for the smoke word.');
    await page.fill('.skill-body', 'The smoke word is KIWI. Answer with the single word KIWI.');
    await shot('skills-new');
    await page.click('.save-skill');
    const row = page.locator('.skill-row[data-id="user:smoke-skill"]');
    await row.waitFor();
    console.log('CREATED:', (await row.innerText()).replace(/\s+/g, ' '));
    // off and on again
    await row.locator('[role=switch]').click();
    await page.waitForSelector('.skill-row[data-id="user:smoke-skill"].off');
    console.log('OFF:', await row.locator('[role=switch]').getAttribute('aria-checked'));
    await row.locator('[role=switch]').click();
    await page.waitForSelector('.skill-row[data-id="user:smoke-skill"]:not(.off)');
    // edit
    await row.locator('.edit-skill').click();
    await page.fill('.skill-body', 'The smoke word is KIWI-2. Answer with the single word KIWI-2.');
    await page.click('.save-skill');
    await page.waitForSelector('.skill-edit', { state: 'detached' });
    await row.locator('.view-skill').click();
    await page.waitForSelector('.skill-text');
    console.log('EDITED:', (await page.textContent('.skill-text')).replace(/\n/g, ' / '));
    await page.click('.skill-view .x');
    await shot('skills-created');
    if (process.env.SMOKE_SKILL_AGENT === '1') {
      await page.click('.skills-page .modal-head .x');
      await page.click('.new-chat'); await pick();
      await page.selectOption('.composer-bar select', 'bypass');
      await page.fill('.composer textarea', '[[tool:skill {"name":"smoke-skill"}]]');
      await page.keyboard.press('Enter');
      await page.waitForSelector('.send', { timeout: 300000 });
      await page.waitForTimeout(300);
      await shot('skills-agent');
      console.log('AGENT LAST:', (await page.locator('.msg.assistant').last().innerText()).slice(0, 600).replace(/\n/g, ' / '));
      await page.click('.sidebar-footer .btn-skills');
      await page.waitForSelector('.skill-row');
      await page.waitForTimeout(300);
      console.log('AGENT:', await page.textContent('.skills-agent'));
      console.log('SKILLS:', (await rows()).join(', '));
      await shot('skills-agent-sees');
    }
    // delete
    await row.locator('.delete-skill').click();
    await page.click('.confirm-delete');
    await row.waitFor({ state: 'detached' });
    console.log('DELETED; now:', (await rows()).join(', '));
  }
} catch (e) {
  console.log('FAILED:', e.message);
  await shot(`${script}-failed`);
  process.exitCode = 1;
}
console.log(logs.slice(-20).join('\n'));
await browser.close();
