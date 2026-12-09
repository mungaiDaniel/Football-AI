import type { ReactNode } from 'react'

interface Props {
  isPending: boolean
  error: Error | null
  children: ReactNode
}

/** Shows a loading or error message, otherwise renders children. */
export default function QueryState({ isPending, error, children }: Props) {
  if (error) {
    return (
      <p role="alert" className="rounded-2xl bg-red-100 px-4 py-3 text-sm font-medium text-red-900">
        {error.message}
      </p>
    )
  }
  if (isPending) return <p className="text-sm text-muted">Loading…</p>
  return <>{children}</>
}
