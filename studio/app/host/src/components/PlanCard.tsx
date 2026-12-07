import { Markdown, type PreviewRequest } from './Markdown';
import { useI18n } from '../i18n';

/** A Plan-mode answer: the plan, and the two ways to carry it out (Manual asks before each change, Bypass does not). */
export function PlanCard({ text, onRun, onPreview }: { text: string; onRun?: (mode: 'manual' | 'bypass') => void; onPreview?: (p: PreviewRequest) => void }) {
  const { t } = useI18n();
  const steps = text.split('\n').filter(l => /^\s*(\d+[.)]|[-*])\s+/.test(l)).length;
  return (
    <div className="plancard">
      <div className="plancard-head">{t('Plan')}{steps ? <span className="muted"> · {t('{0} steps', steps)}</span> : null}</div>
      <Markdown text={text} onPreview={onPreview} />
      {onRun ? (
        <div className="plancard-actions">
          <span className="muted">{t('Nothing has been changed yet.')}</span>
          <span className="spacer" />
          <button className="primary" onClick={() => onRun('manual')}>{t('Carry out (ask before changes)')}</button>
          <button onClick={() => onRun('bypass')}>{t('Carry out without asking')}</button>
        </div>
      ) : null}
    </div>
  );
}
