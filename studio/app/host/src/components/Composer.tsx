import { useRef, useState, type ClipboardEvent, type DragEvent, type KeyboardEvent } from 'react';
import type { Attachment, Mode, Thinking } from '../lib/types';
import { toAttachment, formatBytes } from '../lib/attachments';
import { useI18n } from '../i18n';

interface Props {
  busy: boolean;
  mode: Mode;
  thinking: Thinking;
  agentAvailable: boolean;
  visionOk: boolean;
  onSend: (text: string, attachments: Attachment[]) => void;
  onStop: () => void;
  onMode: (m: Mode) => void;
  onThinking: (t: Thinking) => void;
  onPreview: (a: Attachment) => void;
}

export const MODES: { id: Mode; label: string; hint: string }[] = [
  { id: 'chat', label: 'Chat', hint: 'Talk to the model directly. No tools.' },
  { id: 'manual', label: 'Agent · Manual', hint: 'The agent asks before changing a file or running a command that changes anything.' },
  { id: 'plan', label: 'Agent · Plan', hint: 'Read-only. The agent looks and plans; nothing is changed.' },
  { id: 'bypass', label: 'Agent · Bypass', hint: 'Full access without approval prompts.' },
];
export const THINKING: { id: Thinking; label: string }[] = [
  { id: 'off', label: 'Off' }, { id: 'low', label: 'Low' }, { id: 'medium', label: 'Medium' }, { id: 'high', label: 'High' }, { id: 'xhigh', label: 'X-High' },
];

export function Composer({ busy, mode, thinking, agentAvailable, visionOk, onSend, onStop, onMode, onThinking, onPreview }: Props) {
  const { t } = useI18n();
  const [text, setText] = useState('');
  const [files, setFiles] = useState<Attachment[]>([]);
  const [problem, setProblem] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const area = useRef<HTMLTextAreaElement>(null);

  const add = async (list: FileList | File[]) => {
    setProblem(null);
    for (const f of Array.from(list)) {
      try {
        const a = await toAttachment(f);
        if (a.kind === 'other') { setProblem(t('{0} cannot be read by the model (unsupported file type).', a.name)); continue; }
        if (a.kind === 'image' && !visionOk) setProblem(t('This connection is set to not read pictures; the picture will still be sent.'));
        setFiles(x => [...x, a]);
      } catch (e: any) { setProblem(e.message); }
    }
  };
  const send = () => {
    if (busy || (!text.trim() && !files.length)) return;
    onSend(text.trim(), files);
    setText(''); setFiles([]); setProblem(null);
    area.current?.focus();
  };
  const onKey = (e: KeyboardEvent) => { if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); send(); } };
  const onPaste = (e: ClipboardEvent) => { if (e.clipboardData.files.length) { e.preventDefault(); void add(e.clipboardData.files); } };
  const onDrop = (e: DragEvent) => { e.preventDefault(); setDragging(false); if (e.dataTransfer.files.length) void add(e.dataTransfer.files); };

  return (
    <div className={`composer ${dragging ? 'dragging' : ''}`} onDragOver={e => { e.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={onDrop}>
      {files.length ? (
        <div className="attachments pending">
          {files.map(a => (
            <div key={a.id} className="chip">
              {a.kind === 'image' ? <img src={a.dataUrl} alt="" className="chip-thumb" onClick={() => onPreview(a)} /> : <span onClick={() => onPreview(a)} className="chip-name">{a.name}</span>}
              <span className="muted small">{formatBytes(a.size)}</span>
              <button className="x" onClick={() => setFiles(x => x.filter(y => y.id !== a.id))}>×</button>
            </div>
          ))}
        </div>
      ) : null}
      {problem ? <div className="composer-problem">{problem}</div> : null}
      <textarea ref={area} value={text} onChange={e => setText(e.target.value)} onKeyDown={onKey} onPaste={onPaste} rows={Math.min(10, Math.max(2, text.split('\n').length))}
        placeholder={mode === 'chat' ? t('Message the model… (Enter to send, Shift+Enter for a new line)') : t('Tell the agent what to do…')} />
      <div className="composer-bar">
        <button className="icon" title={t('Attach files or photos')} onClick={() => input.current?.click()}>📎</button>
        <input ref={input} type="file" multiple hidden onChange={e => { if (e.target.files) void add(e.target.files); e.target.value = ''; }} />
        <select value={mode} onChange={e => onMode(e.target.value as Mode)} title={t(MODES.find(m => m.id === mode)?.hint ?? '')}>
          {MODES.map(m => <option key={m.id} value={m.id} disabled={m.id !== 'chat' && !agentAvailable}>{t(m.label)}</option>)}
        </select>
        <label className="think">
          {t('Thinking')}
          <select value={thinking} onChange={e => onThinking(e.target.value as Thinking)}>
            {THINKING.map(x => <option key={x.id} value={x.id}>{t(x.label)}</option>)}
          </select>
        </label>
        <span className="spacer" />
        {busy ? <button className="stop" onClick={onStop}>■ {t('Stop')}</button> : <button className="primary send" disabled={!text.trim() && !files.length} onClick={send}>{t('Send')} ↵</button>}
      </div>
    </div>
  );
}
