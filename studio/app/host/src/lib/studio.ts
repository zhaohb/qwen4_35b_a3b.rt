/**
 * The app state: settings, connections, models, chats, and the send/stream logic.
 * Measurements shown in the status line are taken here, in the browser, from the stream itself:
 *   TTFT  = first reasoning/text frame - the moment the request was sent
 *   tok/s = (output frames - 1) / (last frame - first frame); each frame is one streamed chunk (≈ one token on q4rt)
 */
import { useCallback, useEffect, useRef, useState } from 'react';
import { api, streamChat, uid } from './api';
import type { Chat, ChatSummary, Connection, Frame, Message, ModelInfo, Settings, ToolGroup, AgentStatus, Attachment, Mode, Thinking } from './types';
import { openAiContent, messageText } from './attachments';

export interface ModelsState { loading: boolean; models: ModelInfo[]; error?: string }

const now = () => new Date().toISOString();
const titleFrom = (text: string) => text.replace(/\s+/g, ' ').trim().slice(0, 60) || 'New chat';

export function newChat(settings: Settings | null, from?: Partial<Chat>): Chat {
  return {
    id: uid(), title: 'New chat', createdAt: now(), updatedAt: now(),
    connectionId: from?.connectionId ?? settings?.defaultConnectionId ?? 'q4rt-local',
    model: from?.model ?? settings?.defaultModel ?? '',
    mode: from?.mode ?? 'chat', thinking: from?.thinking ?? settings?.thinking ?? 'high',
    workspacePath: from?.workspacePath ?? settings?.agent.workspace ?? '',
    messages: [],
  };
}

/** The OpenAI messages of a chat for the direct path (reasoning is not sent back). */
export function historyOf(messages: Message[]) {
  return messages.filter(m => !m.streaming && (m.content || m.attachments?.length) && !m.error)
    .map(m => (m.role === 'user' ? { role: 'user', content: openAiContent(m.content, m.attachments) } : { role: 'assistant', content: m.content }));
}

export function useStudio() {
  const [settings, setSettings] = useState<Settings | null>(null);
  const [toolGroups, setToolGroups] = useState<ToolGroup[]>([]);
  const [connections, setConnections] = useState<Connection[]>([]);
  const [catalog, setCatalog] = useState<{ id: string; name: string; baseUrl: string; protocol: string; reasoningFormat?: string }[]>([]);
  const [models, setModels] = useState<Record<string, ModelsState>>({});
  const [chatList, setChatList] = useState<ChatSummary[]>([]);
  const [chat, setChatState] = useState<Chat | null>(null);
  const [agentStatus, setAgentStatus] = useState<AgentStatus | null>(null);
  const [hostError, setHostError] = useState<string | null>(null);
  const loaded = useRef(new Map<string, Chat>());
  const streams = useRef(new Map<string, AbortController>());
  const currentId = useRef<string | null>(null);
  const [, force] = useState(0);

  const show = useCallback((c: Chat | null) => { currentId.current = c?.id ?? null; setChatState(c ? { ...c } : null); }, []);
  /** Apply a change to a loaded chat; re-render if it is the one on screen. */
  const mutate = useCallback((id: string, fn: (c: Chat) => void) => {
    const c = loaded.current.get(id);
    if (!c) return;
    fn(c);
    if (currentId.current === id) setChatState({ ...c, messages: [...c.messages] });
  }, []);

  const refreshChats = useCallback(async () => { try { setChatList((await api.chats()).chats); } catch { /* host gone */ } }, []);
  const refreshConnections = useCallback(async () => {
    const r = await api.connections();
    setConnections(r.connections); setCatalog(r.catalog);
    return r.connections;
  }, []);
  const loadModels = useCallback(async (connectionId: string) => {
    setModels(m => ({ ...m, [connectionId]: { loading: true, models: m[connectionId]?.models ?? [] } }));
    try {
      const r = await api.models(connectionId);
      setModels(m => ({ ...m, [connectionId]: { loading: false, models: r.models } }));
      return r.models;
    } catch (e: any) {
      setModels(m => ({ ...m, [connectionId]: { loading: false, models: [], error: e.message } }));
      return [];
    }
  }, []);
  const refreshAgent = useCallback(async () => { try { setAgentStatus(await api.agentStatus()); } catch { /* host gone */ } }, []);

  useEffect(() => {
    (async () => {
      try {
        const s = await api.settings();
        setSettings(s.settings); setToolGroups(s.toolGroups);
        const conns = await refreshConnections();
        await refreshChats();
        void refreshAgent();
        for (const c of conns) void loadModels(c.id);
        const list = (await api.chats()).chats;
        if (list[0]) await open(list[0].id); else { const c = newChat(s.settings); loaded.current.set(c.id, c); show(c); }
      } catch (e: any) {
        setHostError(`The Q4RT Studio host is not reachable (${e.message}).`);
      }
    })();
    const t = setInterval(refreshAgent, 10_000);
    return () => clearInterval(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const persist = useCallback(async (id: string) => {
    const c = loaded.current.get(id);
    if (!c || !c.messages.length) return;
    c.updatedAt = now();
    try { await api.saveChat({ ...c, messages: c.messages.map(m => ({ ...m, streaming: false })) }); void refreshChats(); } catch { /* shown on next save */ }
  }, [refreshChats]);

  async function open(id: string) {
    let c = loaded.current.get(id);
    if (!c) { c = await api.chat(id); loaded.current.set(id, c); }
    show(c);
  }

  const create = useCallback((from?: Partial<Chat>) => {
    const base = currentId.current ? loaded.current.get(currentId.current) : null;
    const c = newChat(settings, from ?? (base ? { connectionId: base.connectionId, model: base.model, mode: base.mode, thinking: base.thinking, workspacePath: base.workspacePath } : undefined));
    loaded.current.set(c.id, c);
    show(c);
    return c;
  }, [settings, show]);

  const remove = useCallback(async (id: string) => {
    streams.current.get(id)?.abort();
    await api.deleteChat(id).catch(() => {});
    loaded.current.delete(id);
    await refreshChats();
    if (currentId.current === id) {
      const list = (await api.chats()).chats;
      if (list[0]) await open(list[0].id); else create();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [refreshChats, create]);

  const update = useCallback(async (id: string, patch: Partial<Chat>) => {
    if (!loaded.current.has(id)) { try { loaded.current.set(id, await api.chat(id)); } catch { return; } }
    mutate(id, c => Object.assign(c, patch));
    await persist(id);
  }, [mutate, persist]);

  /** Send a message (or regenerate when `text` is null) and stream the reply. */
  const send = useCallback(async (id: string, text: string | null, attachments: Attachment[] = []) => {
    const c = loaded.current.get(id);
    if (!c || streams.current.has(id)) return;
    if (!c.model) { mutate(id, x => x.messages.push({ id: uid(), role: 'assistant', content: '', error: { message: 'Choose a model first (model picker at the top).', code: 'no-model' }, createdAt: now() })); return; }
    if (text !== null) {
      c.messages.push({ id: uid(), role: 'user', content: text, attachments, createdAt: now(), mode: c.mode });
      if (c.title === 'New chat') c.title = titleFrom(text || attachments[0]?.name || '');
    } else {
      while (c.messages.length && c.messages[c.messages.length - 1].role === 'assistant') c.messages.pop();
    }
    const lastUser = [...c.messages].reverse().find(m => m.role === 'user');
    const reply: Message = { id: uid(), role: 'assistant', content: '', reasoning: '', tools: [], createdAt: now(), model: c.model, mode: c.mode, streaming: true, status: 'Sending…', stats: {} };
    const history = historyOf(c.messages);
    c.messages.push(reply);
    mutate(id, () => {});
    void persist(id);

    const ctrl = new AbortController();
    streams.current.set(id, ctrl);
    force(x => x + 1);
    const sentAt = performance.now();
    let firstAt: number | null = null, lastAt: number | null = null, frames = 0, reasoningStart: number | null = null;
    const touch = () => {
      const t = performance.now();
      firstAt ??= t; lastAt = t; frames += 1;
      const s = reply.stats!;
      s.ttftMs = Math.round(firstAt - sentAt);
      s.tokensOut = frames;
      s.tps = frames > 1 && lastAt - firstAt > 200 ? +((frames - 1) / ((lastAt - firstAt) / 1000)).toFixed(1) : s.tps ?? null;
    };
    const onFrame = (f: Frame) => {
      switch (f.type) {
        case 'start': reply.stats!.contextMax = f.contextMax ?? null; reply.status = f.agent ? 'Starting the agent…' : 'Waiting for the first token…'; break;
        case 'reasoning': touch(); reasoningStart ??= performance.now(); reply.reasoning = (reply.reasoning ?? '') + f.text; reply.status = 'Thinking…'; break;
        case 'delta': touch(); if (reasoningStart && !reply.reasoningMs) reply.reasoningMs = Math.round(performance.now() - reasoningStart); reply.content += f.text; reply.status = 'Writing…'; break;
        case 'stats': reply.stats!.hostTps = f.tps ?? null; break;
        case 'context': reply.stats!.contextTokens = f.contextTokens ?? null; if (f.contextMax) reply.stats!.contextMax = f.contextMax; break;
        case 'status': reply.status = f.text || ''; break;
        case 'agent-tool': {
          const tools = reply.tools ?? (reply.tools = []);
          const i = tools.findIndex(t => t.id === f.tool.id);
          if (i >= 0) tools[i] = { ...tools[i], ...f.tool }; else tools.push(f.tool);
          reply.tools = [...tools];
          break;
        }
        case 'done': {
          const s = reply.stats!;
          s.hostTtftMs = f.ttftMs ?? null; s.hostTps = f.tps ?? s.hostTps ?? null; s.tokensIn = f.tokensIn ?? null; s.durationMs = f.durationMs ?? null;
          if (f.tokensOut) s.tokensOut = f.tokensOut;
          // the browser's tok/s uses the server's token count when it reported one
          if (f.tokensOut && firstAt && lastAt && lastAt - firstAt > 200) s.tps = +((f.tokensOut - 1) / ((lastAt - firstAt) / 1000)).toFixed(1);
          s.contextTokens = f.contextTokens ?? s.contextTokens ?? null; if (f.contextMax) s.contextMax = f.contextMax;
          s.finishReason = f.finishReason;
          if (s.tokensIn && s.tokensIn >= 200 && s.ttftMs && s.ttftMs > 0) s.prefillTps = Math.round(s.tokensIn / (s.ttftMs / 1000));
          if (reasoningStart && !reply.reasoningMs) reply.reasoningMs = Math.round((lastAt ?? performance.now()) - reasoningStart);
          break;
        }
        case 'error': reply.error = { message: f.message, code: f.code, details: f.details }; break;
        case 'notice': reply.error = { message: f.message, code: f.code }; break;
        default: break;
      }
      mutate(id, () => {});
    };
    const body = c.mode === 'chat'
      ? { chatId: id, connectionId: c.connectionId, model: c.model, thinking: c.thinking, messages: history }
      : { chatId: id, connectionId: c.connectionId, model: c.model, thinking: c.thinking, mode: c.mode, workspacePath: c.workspacePath || undefined,
          message: messageText(lastUser?.content ?? '', lastUser?.attachments), images: (lastUser?.attachments ?? []).filter(a => a.kind === 'image').map(a => ({ url: a.dataUrl, name: a.name })),
          history: history.slice(0, -1).map(m => ({ role: m.role, content: typeof m.content === 'string' ? m.content : (m.content as any[]).filter(p => p.type === 'text').map(p => p.text).join('\n') })) };
    try {
      await streamChat(body, onFrame, ctrl.signal);
    } catch (e: any) {
      if (!ctrl.signal.aborted) reply.error = { message: `The stream broke off: ${e.message}`, code: 'STREAM' };
    }
    reply.streaming = false; reply.status = undefined;
    if (ctrl.signal.aborted && !reply.stats?.finishReason) reply.stats = { ...reply.stats, finishReason: 'aborted' };
    streams.current.delete(id);
    mutate(id, () => {});
    force(x => x + 1);
    await persist(id);
  }, [mutate, persist]);

  const stop = useCallback(async (id: string) => {
    await api.stop(id).catch(() => {});
    streams.current.get(id)?.abort();
  }, []);

  const approve = useCallback(async (id: string, toolId: string, decision: 'approve' | 'deny') => {
    try { await api.approve(id, toolId, decision); }
    catch (e: any) { mutate(id, c => { const m = c.messages[c.messages.length - 1]; if (m) m.status = e.message; }); }
  }, [mutate]);

  const saveSettings = useCallback(async (patch: Partial<Settings>) => {
    const r = await api.saveSettings(patch);
    setSettings(r.settings); setToolGroups(r.toolGroups);
    window.dispatchEvent(new Event('q4rt-settings'));
    return r.settings;
  }, []);

  return {
    settings, toolGroups, connections, catalog, models, chatList, chat, agentStatus, hostError,
    isStreaming: (id: string | undefined) => !!id && streams.current.has(id),
    open, create, remove, update, send, stop, approve, saveSettings, loadModels, refreshConnections, refreshAgent, refreshChats,
    setMode: (id: string, mode: Mode) => update(id, { mode }),
    setThinking: (id: string, thinking: Thinking) => update(id, { thinking }),
  };
}

export type Studio = ReturnType<typeof useStudio>;
