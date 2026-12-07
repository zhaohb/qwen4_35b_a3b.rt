import { useEffect, useState } from 'react';
import { api } from '../../lib/api';
import { formatBytes } from '../../lib/attachments';
import { useI18n } from '../../i18n';

/** Settings -> Storage: where the data lives and how big it is. */
export function SettingsStorage() {
  const { t } = useI18n();
  const [s, setS] = useState<Awaited<ReturnType<typeof api.storage>> | null>(null);
  useEffect(() => { void api.storage().then(setS); }, []);
  if (!s) return <p>…</p>;
  return (
    <table className="kv">
      <tbody>
        <tr><th>{t('Data folder')}</th><td><code>{s.dataDir}</code></td></tr>
        <tr><th>{t('Chats')}</th><td>{s.chats} · {formatBytes(s.chatBytes)}</td></tr>
        <tr><th>{t('Agent sessions and logs')}</th><td>{formatBytes(s.agentBytes)}</td></tr>
        <tr><th>{t('Total')}</th><td>{formatBytes(s.totalBytes)}</td></tr>
      </tbody>
    </table>
  );
}
