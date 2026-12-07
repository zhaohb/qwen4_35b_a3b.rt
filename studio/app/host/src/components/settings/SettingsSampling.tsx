import { useState } from 'react';
import type { Sampling, Thinking } from '../../lib/types';
import { THINKING } from '../Composer';
import { useI18n } from '../../i18n';

const FIELDS: { key: keyof Sampling; label: string; step: number; min?: number; max?: number; hint: string }[] = [
  { key: 'temperature', label: 'Temperature', step: 0.05, min: 0, max: 2, hint: 'Randomness. Qwen recommends 0.6-0.7 with thinking, 0.7 without. On q4rt, 0 (greedy) enables MTP speculative decoding: about 2x faster decode.' },
  { key: 'top_p', label: 'Top P', step: 0.01, min: 0, max: 1, hint: 'Nucleus sampling.' },
  { key: 'top_k', label: 'Top K', step: 1, min: 0, hint: 'q4rt only. 0 = off.' },
  { key: 'min_p', label: 'Min P', step: 0.01, min: 0, max: 1, hint: 'q4rt only.' },
  { key: 'max_tokens', label: 'Max output tokens', step: 256, min: 1, hint: 'Upper bound for one reply, thinking included.' },
  { key: 'presence_penalty', label: 'Presence penalty', step: 0.1, min: -2, max: 2, hint: '' },
  { key: 'frequency_penalty', label: 'Frequency penalty', step: 0.1, min: -2, max: 2, hint: '' },
  { key: 'repetition_penalty', label: 'Repetition penalty', step: 0.01, min: 0.5, max: 2, hint: 'q4rt only. 1 = off.' },
  { key: 'seed', label: 'Seed', step: 1, hint: 'Empty = random.' },
];

/** Settings -> Sampling: the request parameters for the direct chat path (the agent uses the server defaults plus the thinking level). */
export function SettingsSampling({ sampling, thinking, onSave }: { sampling: Sampling; thinking: Thinking; onSave: (s: Sampling, thinking: Thinking) => Promise<unknown> }) {
  const { t } = useI18n();
  const [s, setS] = useState<Sampling>(sampling);
  const [th, setTh] = useState<Thinking>(thinking);
  const [saved, setSaved] = useState(false);
  const set = (k: keyof Sampling, v: string) => setS(x => ({ ...x, [k]: v === '' ? null : Number(v) }));
  return (
    <div>
      <p className="muted">{t('Used by chats in Chat mode. Fields the server does not know are not sent to other providers.')}</p>
      <div className="form-grid">
        {FIELDS.map(f => (
          <label key={f.key} title={t(f.hint)}>
            {t(f.label)}
            <input type="number" step={f.step} min={f.min} max={f.max} value={(s[f.key] as number | null) ?? ''} onChange={e => set(f.key, e.target.value)} />
          </label>
        ))}
        <label>{t('Default thinking level')}
          <select value={th} onChange={e => setTh(e.target.value as Thinking)}>{THINKING.map(x => <option key={x.id} value={x.id}>{t(x.label)}</option>)}</select>
        </label>
      </div>
      <label className="block">{t('System prompt')}
        <textarea rows={5} value={s.systemPrompt} onChange={e => setS({ ...s, systemPrompt: e.target.value })} placeholder={t('Optional instructions sent at the start of every chat.')} />
      </label>
      <div className="row">
        <button className="primary" onClick={async () => { await onSave(s, th); setSaved(true); setTimeout(() => setSaved(false), 1500); }}>{t('Save')}</button>
        <button onClick={() => setS({ temperature: 0, top_p: 0.95, top_k: 20, min_p: 0, max_tokens: 8192, presence_penalty: 0, frequency_penalty: 0, repetition_penalty: 1, seed: null, systemPrompt: s.systemPrompt })}>{t('Reset to defaults')}</button>
        {saved ? <span className="ok">{t('Saved')}</span> : null}
      </div>
    </div>
  );
}
