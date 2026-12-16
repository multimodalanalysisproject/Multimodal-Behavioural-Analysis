import styles from './Button.module.scss'

export function Button({ variant = 'primary', size = 'md', className = '', ...props }) {
  const classes = [styles.button, styles[variant], styles[size], className].filter(Boolean)
  return <button type="button" className={classes.join(' ')} {...props} />
}
