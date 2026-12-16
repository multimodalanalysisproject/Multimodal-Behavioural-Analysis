import styles from './Card.module.scss'

export function Card({ title, actions, children, as: Tag = 'section' }) {
  return (
    <Tag className={styles.card}>
      {(title || actions) && (
        <header className={styles.header}>
          {title && <h2 className={styles.title}>{title}</h2>}
          {actions && <div className={styles.actions}>{actions}</div>}
        </header>
      )}
      <div className={styles.body}>{children}</div>
    </Tag>
  )
}
