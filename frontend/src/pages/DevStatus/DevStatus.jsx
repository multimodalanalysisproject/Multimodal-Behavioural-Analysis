import { useApiHealth } from '@/hooks/useApiHealth'
import { API_BASE_URL } from '@/api/client'
import { Button } from '@/components/ui/Button/Button'
import { Card } from '@/components/ui/Card/Card'
import { StatusBadge } from '@/components/ui/StatusBadge/StatusBadge'
import styles from './DevStatus.module.scss'

/**
 * Phase 2 development status page. It shows the real state of the backend and
 * database as reported by GET /health. Replaced by the landing page in Phase 8.
 */
export function DevStatus() {
  const { status, data, error, refresh } = useApiHealth()

  return (
    <div className={styles.page}>
      <header className={styles.intro}>
        <p className={styles.eyebrow}>Development build · Phase 2</p>
        <h1>Multimodal Behavioural Feature Extraction</h1>
        <p className={styles.lead}>
          Eye-tracking and speech analysis with deep learning. This page checks that the frontend,
          API and database are connected. Analysis features are built in later phases.
        </p>
      </header>

      <Card
        title="System status"
        actions={
          <Button variant="secondary" size="sm" onClick={refresh} disabled={status === 'loading'}>
            {status === 'loading' ? 'Checking…' : 'Check again'}
          </Button>
        }
      >
        <StatusContent status={status} data={data} error={error} />
      </Card>
    </div>
  )
}

function StatusContent({ status, data, error }) {
  if (status === 'loading' && !data && !error) {
    return <p className={styles.muted}>Contacting the API…</p>
  }

  if (error) {
    return (
      <div role="alert" className={styles.rows}>
        <Row label="API" value={<StatusBadge tone="danger">Unreachable</StatusBadge>} />
        <p className={styles.muted}>
          {error.message} Expected at <code>{API_BASE_URL}</code>. Start the backend with{' '}
          <code>uv run --directory backend uvicorn app.main:app --reload</code>.
        </p>
      </div>
    )
  }

  return (
    <dl className={styles.rows}>
      <Row label="API" value={<StatusBadge tone="success">Reachable</StatusBadge>} />
      <Row
        label="Database"
        value={
          data.database === 'ok' ? (
            <StatusBadge tone="success">Connected</StatusBadge>
          ) : (
            <StatusBadge tone="danger">Unavailable</StatusBadge>
          )
        }
      />
      <Row label="Environment" value={data.environment} />
      <Row label="API version" value={data.app_version} />
      <Row label="ML package version" value={data.ml_package_version} />
    </dl>
  )
}

function Row({ label, value }) {
  return (
    <div className={styles.row}>
      <dt>{label}</dt>
      <dd>{value}</dd>
    </div>
  )
}
