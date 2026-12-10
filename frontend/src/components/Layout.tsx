import { useState } from 'react'
import { NavLink, Outlet } from 'react-router-dom'
import { useCompetition } from '../hooks/useCompetition'
import ApiStatus from './ApiStatus'
import { LiveRecordSummary } from './LiveRecord'

const links = [
  { to: '/', label: 'Fixtures', end: true },
  { to: '/teams', label: 'Teams', end: false },
  { to: '/results', label: 'Results', end: false },
  { to: '/news', label: 'News', end: false },
  { to: '/paper-bets', label: 'Paper bets', end: false },
  { to: '/backtest', label: 'Backtest', end: false },
]

/** The competition emblem from the API on a white disc (the logo is dark on a dark bar). */
function Emblem() {
  const { data } = useCompetition()
  const [failedUrl, setFailedUrl] = useState<string | null>(null)
  const url = data?.emblem_url
  if (!url || failedUrl === url) return null
  return (
    <img
      src={url}
      alt={data.name}
      width={40}
      height={40}
      decoding="async"
      referrerPolicy="no-referrer"
      onError={() => setFailedUrl(url)}
      className="h-10 w-10 shrink-0 rounded-full bg-white object-contain p-1"
    />
  )
}

export default function Layout() {
  return (
    <div className="flex min-h-screen flex-col">
      <header className="on-primary bg-primary text-white shadow-md">
        <div className="mx-auto max-w-5xl px-4">
          <div className="flex items-center justify-between gap-3 py-3">
            <div className="flex items-center gap-3">
              <Emblem />
              <h1 className="text-xl text-white">Football AI</h1>
            </div>
            <ApiStatus />
          </div>
          <nav aria-label="Main" className="-mb-px flex gap-1 overflow-x-auto">
            {links.map(({ to, label, end }) => (
              <NavLink
                key={to}
                to={to}
                end={end}
                className={({ isActive }) =>
                  `border-b-[3px] px-3 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-white/10 ${
                    isActive ? 'border-accent' : 'border-transparent'
                  }`
                }
              >
                {label}
              </NavLink>
            ))}
          </nav>
        </div>
        <div className="border-t border-white/15">
          <div className="mx-auto max-w-5xl px-4">
            <LiveRecordSummary />
          </div>
        </div>
      </header>
      <main className="mx-auto w-full max-w-5xl flex-1 px-4 py-6">
        <Outlet />
      </main>
      <footer className="border-t border-primary/15 bg-white">
        <p className="mx-auto max-w-5xl px-4 py-4 text-center text-sm font-medium text-muted">
          Research and analysis only. Not betting advice.
        </p>
      </footer>
    </div>
  )
}
