import { useTheme } from '@/context/ThemeContext'
import { Button } from '@/components/ui/Button/Button'

export function ThemeToggle() {
  const { theme, toggleTheme } = useTheme()
  const next = theme === 'dark' ? 'light' : 'dark'
  return (
    <Button variant="ghost" size="sm" onClick={toggleTheme} aria-label={`Switch to ${next} theme`}>
      {theme === 'dark' ? 'Light theme' : 'Dark theme'}
    </Button>
  )
}
