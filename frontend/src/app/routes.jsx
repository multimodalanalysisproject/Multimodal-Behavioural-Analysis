import { AppShell } from '@/components/layout/AppShell/AppShell'
import { DevStatus } from '@/pages/DevStatus/DevStatus'
import { NotFound } from '@/pages/NotFound/NotFound'

// Route table. Landing, auth, dashboard and domain routes are added in Phase 8
// (see documentation/SYSTEM_ARCHITECTURE.md §3.2).
export const routes = [
  {
    element: <AppShell />,
    children: [
      { index: true, element: <DevStatus /> },
      { path: '*', element: <NotFound /> },
    ],
  },
]
