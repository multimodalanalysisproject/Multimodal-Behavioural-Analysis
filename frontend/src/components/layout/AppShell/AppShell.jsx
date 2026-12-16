import { Link, Outlet } from 'react-router'
import { ThemeToggle } from '@/components/layout/ThemeToggle/ThemeToggle'
import styles from './AppShell.module.scss'

export function AppShell() {
  return (
    <div className={styles.shell}>
      <a className={styles.skipLink} href="#main">
        Skip to content
      </a>
      <header className={styles.topbar}>
        <Link to="/" className={styles.brand}>
          <span className={styles.logo} aria-hidden="true" />
          Multimodal Behavioural Analysis
        </Link>
        <ThemeToggle />
      </header>
      <main id="main" className={styles.main}>
        <Outlet />
      </main>
    </div>
  )
}
