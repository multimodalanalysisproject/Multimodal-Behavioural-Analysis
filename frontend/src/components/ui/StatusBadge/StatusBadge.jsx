import styles from './StatusBadge.module.scss'

/** tone: 'success' | 'warning' | 'danger' | 'neutral' */
export function StatusBadge({ tone = 'neutral', children }) {
  return (
    <span className={`${styles.badge} ${styles[tone]}`}>
      <span className={styles.dot} aria-hidden="true" />
      {children}
    </span>
  )
}
