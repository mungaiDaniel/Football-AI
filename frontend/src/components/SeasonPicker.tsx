import type { Season } from '../api/types'

interface Props {
  seasons: Season[]
  value: Season | undefined
  onChange: (season: Season) => void
}

export default function SeasonPicker({ seasons, value, onChange }: Props) {
  return (
    <label className="flex items-center gap-2 text-sm font-semibold text-primary">
      Season
      <select
        value={value ?? ''}
        onChange={(e) => onChange(e.target.value)}
        className="rounded-xl border border-primary/60 bg-white px-3 py-1.5 text-sm font-medium text-ink shadow-card"
      >
        {seasons.map((s) => (
          <option key={s} value={s}>
            {s.replace('-', '/')}
          </option>
        ))}
      </select>
    </label>
  )
}

