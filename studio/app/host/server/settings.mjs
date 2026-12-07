/** The app's settings (one JSON file in the data folder). Secrets live in model-providers.json, not here. */
import { join } from 'node:path';
import { readJson, writeAtomic } from './util.mjs';

export const DEFAULT_SETTINGS = Object.freeze({
  language: 'auto',                 // auto | en | zh
  theme: 'dark',                    // dark | light
  defaultConnectionId: 'q4rt-local',
  defaultModel: null,
  sampling: {
    temperature: 0, top_p: 0.95, top_k: 20, min_p: 0, max_tokens: 8192,
    presence_penalty: 0, frequency_penalty: 0, repetition_penalty: 1, seed: null,
    systemPrompt: '',
  },
  thinking: 'high',                 // off | low | medium | high | xhigh
  tools: {
    off: [],                        // tool group ids switched off (agent/tools-catalog.mjs)
    webWithoutAsking: false,
    blockedFolders: [],
  },
  mcpServers: {},                   // name -> { command, args, env, cwd } | { url, headers } ; { disabled: true } to keep but switch off
  agent: { defaultMode: 'chat', workspace: '' },
});

const merge = (base, over) => {
  if (!over || typeof over !== 'object' || Array.isArray(over)) return over === undefined ? base : over;
  const out = { ...base };
  for (const [k, v] of Object.entries(over)) out[k] = base && typeof base[k] === 'object' && base[k] !== null && !Array.isArray(base[k]) ? merge(base[k], v) : v;
  return out;
};

export function createSettings({ directory }) {
  const file = join(directory, 'settings.json');
  let current = merge(DEFAULT_SETTINGS, readJson(file, {}));
  return {
    get: () => current,
    update(patch) {
      current = merge(current, patch ?? {});
      // mcpServers is replaced as a whole (a removed server must disappear)
      if (patch && 'mcpServers' in patch) current.mcpServers = patch.mcpServers ?? {};
      if (patch?.tools && 'off' in patch.tools) current.tools.off = Array.isArray(patch.tools.off) ? patch.tools.off : [];
      writeAtomic(file, JSON.stringify(current, null, 2));
      return current;
    },
  };
}
