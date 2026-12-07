/**
 * The chats, one JSON file each in <data>/chats (the idea of Strata's server/chat-store.mjs: files owned by the host, not the
 * browser's storage; rewritten small). The page sends the whole chat; the host stores it atomically and keeps a list in memory.
 */
import { mkdirSync, readdirSync, readFileSync, rmSync, statSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { writeAtomic, HttpError } from './util.mjs';

const ID = /^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/;
export const validChatId = id => typeof id === 'string' && ID.test(id);

export function createChatStore({ directory }) {
  const root = join(directory, 'chats');
  mkdirSync(root, { recursive: true });
  const index = new Map();   // id -> summary
  const summary = (chat, bytes) => ({
    id: chat.id, title: String(chat.title ?? '').slice(0, 200) || 'New chat', createdAt: chat.createdAt ?? null, updatedAt: chat.updatedAt ?? null,
    model: chat.model ?? null, mode: chat.mode ?? 'chat', pinned: !!chat.pinned, messages: Array.isArray(chat.messages) ? chat.messages.length : 0, bytes,
  });
  for (const name of readdirSync(root)) {
    if (name.endsWith('.tmp')) { try { rmSync(join(root, name)); } catch { /* left over */ } continue; }
    if (!name.endsWith('.json')) continue;
    try {
      const text = readFileSync(join(root, name), 'utf8');
      const chat = JSON.parse(text);
      if (validChatId(chat.id)) index.set(chat.id, summary(chat, text.length));
    } catch { /* an unreadable chat is left alone */ }
  }
  const file = id => { if (!validChatId(id)) throw new HttpError(400, 'Invalid chat id.'); return join(root, `${id}.json`); };
  return {
    list: () => [...index.values()].sort((a, b) => String(b.updatedAt).localeCompare(String(a.updatedAt))),
    get(id) {
      const f = file(id);
      if (!existsSync(f)) throw new HttpError(404, 'This chat does not exist.', 'chat-missing');
      return JSON.parse(readFileSync(f, 'utf8'));
    },
    put(id, chat) {
      if (!chat || typeof chat !== 'object' || chat.id !== id) throw new HttpError(400, 'The chat id does not match.');
      const text = JSON.stringify(chat);
      writeAtomic(file(id), text);
      index.set(id, summary(chat, text.length));
      return index.get(id);
    },
    remove(id) { rmSync(file(id), { force: true }); index.delete(id); },
    bytes: () => [...index.values()].reduce((n, c) => n + (c.bytes ?? 0), 0),
    root,
  };
}

/** Total size of a folder (for Settings -> Storage). */
export function folderBytes(dir) {
  let total = 0;
  const walk = d => {
    let entries = [];
    try { entries = readdirSync(d, { withFileTypes: true }); } catch { return; }
    for (const e of entries) {
      const p = join(d, e.name);
      if (e.isDirectory()) walk(p); else { try { total += statSync(p).size; } catch { /* gone */ } }
    }
  };
  walk(dir);
  return total;
}
