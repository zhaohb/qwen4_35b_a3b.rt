import type { Chat, ChatSummary, Connection, ModelInfo, Settings, ToolGroup, AgentStatus, EngineInfo, UsageSummary, Frame, SkillsList, SkillDetail, MonitorSnapshot, ExpertsSnapshot } from './types';

export class ApiError extends Error {
  constructor(message: string, public status: number, public code?: string) { super(message); }
}

async function call<T>(method: string, path: string, body?: unknown): Promise<T> {
  const res = await fetch(path, { method, headers: body !== undefined ? { 'content-type': 'application/json' } : undefined, body: body !== undefined ? JSON.stringify(body) : undefined });
  const text = await res.text();
  let data: any = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = { error: text }; }
  if (!res.ok) throw new ApiError(data?.error ?? `HTTP ${res.status}`, res.status, data?.code);
  return data as T;
}

export const api = {
  health: () => call<{ ok: boolean; version: string; dataDir: string }>('GET', '/api/health'),
  connections: () => call<{ connections: Connection[]; catalog: { id: string; name: string; baseUrl: string; protocol: string; reasoningFormat?: string }[] }>('GET', '/api/connections'),
  saveConnection: (c: Partial<Connection> & { apiKey?: string; clearKey?: boolean }) => call<Connection>('POST', '/api/connections', c),
  deleteConnection: (id: string) => call('DELETE', `/api/connections/${encodeURIComponent(id)}`),
  models: (connectionId: string) => call<{ models: ModelInfo[] }>('GET', `/api/models?connectionId=${encodeURIComponent(connectionId)}`),
  engine: (connectionId: string) => call<EngineInfo>('GET', `/api/engine?connectionId=${encodeURIComponent(connectionId)}`),
  settings: () => call<{ settings: Settings; toolGroups: ToolGroup[] }>('GET', '/api/settings'),
  saveSettings: (patch: Partial<Settings>) => call<{ settings: Settings; toolGroups: ToolGroup[] }>('PUT', '/api/settings', patch),
  chats: () => call<{ chats: ChatSummary[] }>('GET', '/api/chats'),
  chat: (id: string) => call<Chat>('GET', `/api/chats/${encodeURIComponent(id)}`),
  saveChat: (chat: Chat) => call<ChatSummary>('PUT', `/api/chats/${encodeURIComponent(chat.id)}`, chat),
  deleteChat: (id: string) => call('DELETE', `/api/chats/${encodeURIComponent(id)}`),
  stop: (chatId: string) => call('POST', '/api/chat/stop', { chatId }),
  approve: (chatId: string, toolId: string, decision: 'approve' | 'deny') => call('POST', '/api/chat/approval', { chatId, toolId, decision }),
  agentStatus: () => call<AgentStatus>('GET', '/api/agent/status'),
  usage: (days = 30) => call<UsageSummary>('GET', `/api/usage?days=${days}`),
  skills: (agent = true) => call<SkillsList>('GET', `/api/skills${agent ? '' : '?agent=0'}`),
  skill: (id: string) => call<SkillDetail>('GET', `/api/skills/${encodeURIComponent(id)}`),
  createSkill: (s: { name: string; description: string; body: string; enabled?: boolean }) => call<SkillDetail>('POST', '/api/skills', s),
  updateSkill: (id: string, s: { name?: string; description?: string; body?: string; enabled?: boolean }) => call<SkillDetail>('PUT', `/api/skills/${encodeURIComponent(id)}`, s),
  deleteSkill: (id: string) => call<{ ok: boolean; backupDir: string }>('DELETE', `/api/skills/${encodeURIComponent(id)}`),
  monitor: (connectionId: string) => call<MonitorSnapshot>('GET', `/api/monitor?connectionId=${encodeURIComponent(connectionId)}`),
  monitorExperts: (connectionId: string) => call<ExpertsSnapshot>('GET', `/api/monitor/experts?connectionId=${encodeURIComponent(connectionId)}`),
  storage: () => call<{ dataDir: string; chats: number; chatBytes: number; totalBytes: number; agentBytes: number }>('GET', '/api/storage'),
};

/** POST /api/chat/stream and call onFrame for each NDJSON frame. Resolves when the stream ends. */
export async function streamChat(body: unknown, onFrame: (f: Frame) => void, signal?: AbortSignal): Promise<void> {
  const res = await fetch('/api/chat/stream', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body), signal });
  if (!res.ok || !res.body) {
    const text = await res.text().catch(() => '');
    let msg = text; try { msg = JSON.parse(text).error ?? text; } catch { /* plain */ }
    onFrame({ type: 'error', message: msg || `HTTP ${res.status}`, code: `HTTP_${res.status}` });
    return;
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = '';
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, i).trim();
      buf = buf.slice(i + 1);
      if (!line) continue;
      try { onFrame(JSON.parse(line) as Frame); } catch { /* a broken line is skipped */ }
    }
  }
}

export const uid = () => (crypto.randomUUID?.() ?? Math.random().toString(36).slice(2)).replace(/-/g, '').slice(0, 20);
