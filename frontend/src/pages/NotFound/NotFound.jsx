import { Link } from 'react-router'
import styles from './NotFound.module.scss'

export function NotFound() {
  return (
    <div className={styles.page}>
      <h1>Page not found</h1>
      <p>The page you requested does not exist.</p>
      <Link to="/">Return to the start page</Link>
    </div>
  )
}
