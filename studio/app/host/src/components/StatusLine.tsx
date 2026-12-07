import type { Message } from '../lib/types';
import { ContextRing } from './ContextRing';
import { useI18n } from '../i18n';

const fmtK = (n: number) => (n >= 10000 ? `${(n / 1000).toFixed(1)}k` : String(n));

/** The line under the composer: what the last (or running) reply measured. TTFT and tok/s are measured in this page from the stream. */
export function StatusLine({ message, model }: { message: Message | undefined; model: string }) {
  const { t } = useI18n();
  const s = message?.stats ?? {};
  const live = !!message?.streaming;
  const used = s.contextTokens ?? null, max = s.contextMax ?? null;
  return (
    <div className="statusline">
      <span className="model-name" title={model}>{model || t('No model')}</span>
      {live && message?.status && <span className="status-live">{t(message.status)}</span>}
      <span className="spacer" />
      {s.ttftMs != null && <span title={t('Time to first token, measured in this window from the stream')}>TTFT {(s.ttftMs / 1000).toFixed(2)} s</span>}
      {s.prefillTps != null && <span title={t('Prompt tokens per second (prompt tokens / TTFT)')}>{t('prefill {0} tok/s', s.prefillTps)}</span>}
      {s.tps != null && <span title={t('Output tokens per second, measured in this window from the stream')}>{s.tps.toFixed(1)} tok/s</span>}
      {s.tokensOut != null && <span>{t('{0} out', fmtK(s.tokensOut))}{s.tokensIn != null ? ` · ${t('{0} in', fmtK(s.tokensIn))}` : ''}</span>}
      {max ? (
        <span className="ctx" title={t('Context: {0} of {1} tokens', used ?? '?', max)}>
          <ContextRing used={used} max={max} /> {used != null ? `${Math.round((100 * used) / max)}%` : ''}
        </span>
      ) : null}
    </div>
  );
}
