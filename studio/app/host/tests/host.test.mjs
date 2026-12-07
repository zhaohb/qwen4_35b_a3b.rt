import { test } from 'node:test';
import assert from 'node:assert/strict';
import { buildProfile, routeFor, MODE_PRESETS, effortOf } from '../server/agent/profile.mjs';
import { thinkingFields, samplingFields } from '../server/inference.mjs';
import { imageParts, withEarlierConversation } from '../server/agent/agent-bridge.mjs';
import { normalizeBaseUrl, serverRoot } from '../server/model-providers.mjs';

const q4rt = { id: 'q4rt-local', name: 'Q4RT', protocol: 'openai-chat', baseUrl: 'http://127.0.0.1:8011/v1', apiKey: '', reasoningFormat: 'q4rt', vision: true };

test('profile: one route per model, chat-template thinking, keys by name only', () => {
  const p = buildProfile({ routes: [{ connection: { ...q4rt, apiKey: 'secret-key-123' }, modelId: 'Qwen4-35B-A3B-GPTQ-Int4', contextMax: 65536 }], tools: { off: [] }, mcpServers: {} });
  assert.equal(p.routes.length, 1);
  assert.ok(!p.patch.includes('secret-key-123'), 'the key value is never in the patch');
  assert.ok(Object.values(p.env).includes('secret-key-123'));
  const r = routeFor(p, 'q4rt-local', 'Qwen4-35B-A3B-GPTQ-Int4');
  assert.equal(r.contextWindow, 65536);
  const entries = JSON.parse(p.patch.replace(/^#.*\n/, ''));
  const llm = entries.find(e => e.id === 'llm-pi-ai').config.providers[r.route];
  assert.equal(llm.api, 'openai-completions');
  assert.equal(llm.compat.thinkingFormat, 'chat-template');
  assert.equal(llm.models[0].reasoningEfforts.max, 'xhigh');
  const perm = entries.find(e => e.id === 'permission').config;
  assert.deepEqual(Object.keys(perm.presets).sort(), Object.values(MODE_PRESETS).map(m => m.key).sort());
  assert.ok(entries.some(e => e.insert?.some(x => x.id === 'q4rt-gate')));
});

test('profile: MCP secrets travel as environment values', () => {
  const p = buildProfile({ routes: [{ connection: q4rt, modelId: 'm' }], mcpServers: { docs: { url: 'http://x/mcp', headers: { Authorization: 'Bearer abc123456' } }, off: { command: 'x', disabled: true } } });
  assert.ok(!p.patch.includes('abc123456'));
  assert.ok(p.patch.includes('!!js process.env.Q4RT_MCP_0_H_AUTHORIZATION'));
  assert.ok(!p.patch.includes('"serverName": "off"'));
});

test('thinking fields for q4rt', () => {
  assert.deepEqual(thinkingFields(q4rt, 'off'), { reasoning_effort: 'none', chat_template_kwargs: { enable_thinking: false } });
  assert.deepEqual(thinkingFields(q4rt, 'xhigh'), { reasoning_effort: 'xhigh', chat_template_kwargs: { enable_thinking: true } });
  assert.deepEqual(thinkingFields({ reasoningFormat: 'effort' }, 'xhigh'), { reasoning_effort: 'high' });
  assert.equal(effortOf('xhigh'), 'max');
});

test('sampling: q4rt gets top_k, others do not', () => {
  const s = { temperature: 0.6, top_k: 20, seed: null, max_tokens: '512' };
  assert.deepEqual(samplingFields(q4rt, s), { temperature: 0.6, top_k: 20, max_tokens: 512 });
  assert.deepEqual(samplingFields({ reasoningFormat: 'effort' }, s), { temperature: 0.6, max_tokens: 512 });
});

test('agent prompt helpers', () => {
  assert.deepEqual(imageParts([{ url: 'data:image/png;base64,AAAA', name: 'a.png' }, { url: 'http://x' }]), [{ type: 'image', mediaType: 'image/png', data: 'AAAA', name: 'a.png' }]);
  assert.match(withEarlierConversation([{ role: 'user', content: 'hi' }, { role: 'assistant', content: 'hello' }], 'next'), /User: hi[\s\S]*Assistant: hello[\s\S]*next$/);
});

test('base URL rules', () => {
  assert.equal(normalizeBaseUrl('http://127.0.0.1:8011/v1/'), 'http://127.0.0.1:8011/v1');
  assert.throws(() => normalizeBaseUrl('http://h/v1/chat/completions'));
  assert.equal(serverRoot('http://h:8011/v1'), 'http://h:8011');
});

test('agent NO_PROXY: private model servers bypass the corporate proxy', async () => {
  const { agentNoProxy, isPrivateHost } = await import('../server/agent/profile.mjs');
  assert.ok(isPrivateHost('127.0.0.1') && isPrivateHost('192.168.1.2') && isPrivateHost('localhost'));
  assert.ok(!isPrivateHost('api.openai.com') && !isPrivateHost('8.8.8.8'));
  const np = agentNoProxy(['http://127.0.0.1:8011/v1', 'https://api.openai.com/v1'], { NO_PROXY: '.example.com' }).split(',');
  assert.ok(np.includes('127.0.0.1') && np.includes('.example.com') && !np.includes('api.openai.com'));
  const p = buildProfile({ routes: [{ connection: q4rt, modelId: 'm' }] });
  assert.ok(p.env.NO_PROXY.includes('127.0.0.1') && p.env.no_proxy === p.env.NO_PROXY);
});
