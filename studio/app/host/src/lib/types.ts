export type Role = 'user' | 'assistant';
export type Mode = 'chat' | 'manual' | 'plan' | 'bypass';
export type Thinking = 'off' | 'low' | 'medium' | 'high' | 'xhigh';

export interface Attachment {
  id: string;
  name: string;
  kind: 'image' | 'text' | 'pdf' | 'table' | 'other';
  mime: string;
  size: number;
  /** data: URL for images (sent as image_url) and for pdf previews */
  dataUrl?: string;
  /** extracted text (text files, csv, pdf text) sent to the model */
  text?: string;
}

export interface ToolCard {
  id: string;
  name: string;
  args?: Record<string, unknown>;
  preview?: string;
  effect?: string;
  scope?: 'shell' | 'write' | 'read' | 'connected';
  verb?: string;
  target?: string;
  state: 'running' | 'proposed' | 'done' | 'denied' | 'error';
  result?: string;
  durationMs?: number;
  approved?: boolean;
  superseded?: boolean;
}

export interface Stats {
  /** measured in the browser from the stream */
  ttftMs?: number | null;
  tps?: number | null;
  tokensOut?: number | null;
  /** reported by the host / server */
  hostTtftMs?: number | null;
  hostTps?: number | null;
  tokensIn?: number | null;
  /** prompt tokens / TTFT: prefill speed as seen from this window */
  prefillTps?: number | null;
  durationMs?: number | null;
  contextTokens?: number | null;
  contextMax?: number | null;
  finishReason?: string;
}

export interface Message {
  id: string;
  role: Role;
  content: string;
  reasoning?: string;
  reasoningMs?: number;
  attachments?: Attachment[];
  tools?: ToolCard[];
  stats?: Stats;
  error?: { message: string; code?: string; details?: string };
  model?: string;
  mode?: Mode;
  status?: string;
  streaming?: boolean;
  createdAt: string;
}

export interface Chat {
  id: string;
  title: string;
  createdAt: string;
  updatedAt: string;
  connectionId: string;
  model: string;
  mode: Mode;
  thinking: Thinking;
  workspacePath?: string;
  pinned?: boolean;
  messages: Message[];
}

export interface ChatSummary {
  id: string; title: string; createdAt: string | null; updatedAt: string | null; model: string | null; mode: Mode; pinned: boolean; messages: number;
}

export interface Connection {
  id: string; kind: 'custom'; name: string; protocol: 'openai-chat' | 'openai-responses' | 'anthropic'; baseUrl: string;
  apiKeySet: boolean; reasoningFormat: 'q4rt' | 'effort' | 'none'; vision: boolean; contextMax?: number | null; builtin?: boolean;
}

export interface ModelInfo { id: string; contextMax: number | null; ownedBy?: string | null }

export interface Sampling {
  temperature: number | null; top_p: number | null; top_k: number | null; min_p: number | null; max_tokens: number | null;
  presence_penalty: number | null; frequency_penalty: number | null; repetition_penalty: number | null; seed: number | null; systemPrompt: string;
}

export interface McpServer { command?: string; args?: string[]; env?: Record<string, string>; cwd?: string; url?: string; headers?: Record<string, string>; disabled?: boolean; timeoutSec?: number }

export interface Settings {
  language: 'auto' | 'en' | 'zh';
  theme: 'dark' | 'light';
  defaultConnectionId: string;
  defaultModel: string | null;
  sampling: Sampling;
  thinking: Thinking;
  tools: { off: string[]; webWithoutAsking: boolean; blockedFolders: string[] };
  mcpServers: Record<string, McpServer>;
  agent: { defaultMode: Mode; workspace: string };
}

export interface ToolGroup { id: string; area: string; name: string; about: string; asks: boolean }

export interface AgentStatus {
  state: 'unavailable' | 'idle' | 'starting' | 'ready' | 'error';
  reason?: string | null; detail?: string | null; code?: string;
  harness?: { version: string | null; dir?: string };
  activeTurns?: number; pendingApprovals?: number;
}

export interface EngineInfo {
  root: string;
  health: { status: number; ok: boolean; loading: boolean; body?: unknown; error?: string; latencyMs: number };
  models: ModelInfo[] | null; modelsError: string | null; checkedAt: string;
}

export interface UsageSummary {
  days: number;
  total: { replies: number; tokensIn: number; tokensOut: number; agentTurns: number; errors: number };
  medianTtftMs: number | null; medianTps: number | null;
  byDay: { day: string; replies: number; tokensIn: number; tokensOut: number }[];
  byModel: { model: string; replies: number; tokensIn: number; tokensOut: number; avgTps: number | null; avgTtftMs: number | null }[];
  recent: { at: string; model: string; agent: boolean; tokensIn: number | null; tokensOut: number | null; ttftMs: number | null; tps: number | null; error: string | null }[];
}

/** A frame of /api/chat/stream (NDJSON). */
export type Frame =
  | { type: 'queued'; requestId?: string }
  | { type: 'start'; model?: string; contextMax?: number | null; agent?: boolean; mode?: Mode }
  | { type: 'reasoning'; text: string }
  | { type: 'delta'; text: string }
  | { type: 'stats'; tokensOut?: number; tps?: number; ttftMs?: number }
  | { type: 'context'; contextTokens?: number; contextMax?: number }
  | { type: 'status'; phase?: string; code?: string; text?: string; key?: string; values?: unknown[] }
  | { type: 'agent-tool'; tool: ToolCard }
  | { type: 'done'; ttftMs?: number | null; tps?: number | null; tokensIn?: number | null; tokensOut?: number | null; durationMs?: number | null; finishReason?: string; cancelled?: boolean; contextTokens?: number | null; contextMax?: number | null }
  | { type: 'error'; message: string; code?: string; details?: string; notice?: boolean }
  | { type: 'notice'; message: string; code?: string }
  | { type: 'beat' };

export type SkillSource = 'user' | 'shared' | 'bundled';
export interface Skill {
  id: string; source: SkillSource; name: string; slug: string; agentName: string | null; description: string; path: string;
  enabled: boolean; editable: boolean; bytes: number; problem: null | 'no-name' | 'empty';
}
export interface SkillDetail extends Skill { body: string; text: string }
export interface SkillsList {
  skills: Skill[];
  dirs: { user: string; live: string; shared: string; bundled: string; removed: string };
  /** what the running agent's `skills/list` returned; null when no agent session is open */
  agentSeen: { name: string; description: string; path: string | null; modelInvocable: boolean }[] | null;
}

export interface SlotState { slot: number; state: 'idle' | 'prefill' | 'decoding'; prompt?: number | null; produced?: number | null; cached?: number | null; greedy?: boolean; chunksLeft?: number | null }
export interface ServerMetrics {
  model: string | null; slots: number; busy: number; waiting: number;
  prefill: { slot: number; chunksLeft: number | null } | null;
  running: { slot: number; prompt: number | null; produced: number | null; cached: number | null; greedy: boolean }[];
  stepMs: number[]; stepRows: number[]; tokS: number | null; requestsTotal: number | null; tokensTotal: number | null; uptimeS: number | null;
  offload: OffloadMetrics | null;
}
/** Expert uses by where the expert was: T0 (resident), T1 (slot cache), a prefetched slot, a read from disk at the handoff. */
export interface TierUses { t0: number; t1: number; prefetched: number; disk: number }
export interface OffloadMetrics {
  uses: TierUses; prefetchReads: number | null; stallS: number | null; layers: number | null; experts: number | null; t0PerLayer: number | null;
  heatRanked: boolean; t1Slots: number | null; t1Used: number | null; t0Gb: number | null; t1Gb: number | null; budgetGb: number | null; allocatedGb: number | null;
  /** shares (%) over the last interval with work, and the read wait in ms per second */
  recent: (TierUses & { uses: number; stallMsPerS: number | null }) | null;
  /** nothing ran since the previous sample */
  idle?: boolean;
}
export interface ExpertsSnapshot {
  available: boolean; at: number; reason?: string; message?: string;
  layers?: number; experts?: number; counts?: number[][]; tiers?: number[][]; layerUses?: number[][];
}
export interface MonitorSnapshot {
  connectionId: string; url: string; root: string; at: number; latencyMs: number | null;
  available: boolean; reason: null | 'no-endpoint' | 'unreachable' | 'http' | 'bad-json'; status: number | null; message: string | null;
  metrics: ServerMetrics | null; slots: SlotState[];
  history: { t: number; tokS: number | null; stepMs: number | null; busy: number | null; waiting: number | null; diskPct?: number | null; stallMsPerS?: number | null }[];
}
