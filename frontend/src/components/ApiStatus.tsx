import { useHealth } from '../hooks/useHealth'

/** Small header indicator (for the purple bar): green "API OK", amber DB error, pink API error. */
export default function ApiStatus() {
  const { data, error, isPending } = useHealth()

  let dot = 'bg-white/60'
  let text = 'Checking…'
  let title = 'Checking the API'
  if (error) {
    dot = 'bg-pink'
    text = 'API error'
    title = error.message
  } else if (data) {
    if (data.db === 'error') {
      dot = 'bg-amber-400'
      text = 'DB error'
      title = data.message ?? 'database error'
    } else {
      dot = 'bg-accent'
      text = 'API OK'
      title = 'API and database are reachable'
    }
  }

  return (
    <span
      title={title}
      aria-live="polite"
      className="inline-flex items-center gap-1.5 text-xs font-semibold text-white"
    >
      <span className={`h-2 w-2 rounded-full ${isPending ? 'animate-pulse' : ''} ${dot}`} />
      {text}
    </span>
  )
}
