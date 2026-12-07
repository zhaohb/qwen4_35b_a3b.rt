import type { Attachment, Message } from '../lib/types';
import { Markdown, type PreviewRequest } from './Markdown';
import { ReasoningBlock } from './ReasoningBlock';
import { ToolCard } from './ToolCard';
import { PlanCard } from './PlanCard';
import { formatBytes } from '../lib/attachments';
import { useI18n } from '../i18n';

interface Props {
  message: Message;
  last: boolean;
  onRetry?: () => void;
  onDecide?: (toolId: string, d: 'approve' | 'deny') => Promise<void> | void;
  onPreview?: (p: PreviewRequest) => void;
  onPresent?: (path: string) => void;
  onRunPlan?: (mode: 'manual' | 'bypass') => void;
}

/** What the preview panel shows for an attachment. */
export function attachmentPreview(a: Attachment): PreviewRequest {
  if (a.kind === 'image') return { kind: 'image', title: a.name, dataUrl: a.dataUrl };
  if (a.kind === 'pdf') return { kind: 'pdf', title: a.name, dataUrl: a.dataUrl };
  if (a.kind === 'table') return { kind: 'table', title: a.name, content: a.text, lang: a.name.toLowerCase().endsWith('.tsv') ? 'tsv' : 'csv' };
  if (/\.(md|markdown)$/i.test(a.name)) return { kind: 'markdown', title: a.name, content: a.text };
  if (/\.html?$/i.test(a.name)) return { kind: 'html', title: a.name, content: a.text };
  return { kind: 'code', title: a.name, content: a.text ?? '', lang: a.name.split('.').pop() };
}

export function MessageView({ message: m, last, onRetry, onDecide, onPreview, onPresent, onRunPlan }: Props) {
  const { t } = useI18n();
  if (m.role === 'user') {
    return (
      <div className="msg user">
        {m.attachments?.length ? (
          <div className="attachments">
            {m.attachments.map(a => (a.kind === 'image'
              ? <img key={a.id} src={a.dataUrl} alt={a.name} className="thumb" onClick={() => onPreview?.(attachmentPreview(a))} />
              : <button key={a.id} className="chip" onClick={() => onPreview?.(attachmentPreview(a))}>{a.name} <span className="muted">{formatBytes(a.size)}</span></button>))}
          </div>
        ) : null}
        {m.content ? <div className="bubble">{m.content}</div> : null}
      </div>
    );
  }
  const isPlan = m.mode === 'plan' && !m.streaming && !!m.content && !m.error;
  return (
    <div className="msg assistant">
      {m.reasoning ? <ReasoningBlock text={m.reasoning} live={!!m.streaming} ms={m.reasoningMs} /> : null}
      {m.tools?.map(card => <ToolCard key={card.id} card={card} onDecide={d => onDecide?.(card.id, d)} onPresent={onPresent} />)}
      {isPlan ? <PlanCard text={m.content} onRun={last ? onRunPlan : undefined} onPreview={onPreview} /> : m.content ? <Markdown text={m.content} onPreview={onPreview} /> : null}
      {m.streaming && !m.content && !m.reasoning && !m.tools?.length ? <div className="typing"><span /><span /><span /></div> : null}
      {m.error ? (
        <div className="error-box">
          <div>{t(m.error.message)}</div>
          {m.error.details ? <details><summary>{t('Details')}</summary><pre>{m.error.details}</pre></details> : null}
          {last && onRetry ? <button onClick={onRetry}>{t('Try again')}</button> : null}
        </div>
      ) : null}
      {!m.streaming && (m.content || m.error) ? (
        <div className="msg-actions">
          {m.content ? <button className="link" onClick={() => navigator.clipboard.writeText(m.content)}>{t('Copy')}</button> : null}
          {last && onRetry && !m.error ? <button className="link" onClick={onRetry}>{t('Regenerate')}</button> : null}
          {m.stats?.finishReason === 'length' ? <span className="warn">{t('Cut off at the output limit')}</span> : null}
          {m.stats?.finishReason === 'aborted' ? <span className="muted">{t('Stopped')}</span> : null}
          <span className="spacer" />
          {m.stats?.ttftMs != null ? <span className="muted">TTFT {(m.stats.ttftMs / 1000).toFixed(2)} s</span> : null}
          {m.stats?.prefillTps != null ? <span className="muted">{t('prefill {0} tok/s', m.stats.prefillTps)}</span> : null}
          {m.stats?.tps != null ? <span className="muted">{m.stats.tps.toFixed(1)} tok/s</span> : null}
          {m.model ? <span className="muted">{m.model}</span> : null}
        </div>
      ) : null}
    </div>
  );
}
