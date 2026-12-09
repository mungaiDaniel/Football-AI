import { pct } from '../lib/format'

interface Props {
  home: number
  draw: number
  away: number
  homeLabel: string
  awayLabel: string
}

/** Home / draw / away as one three-part bar, with the exact percentages written underneath. */
export default function ProbabilityBar({ home, draw, away, homeLabel, awayLabel }: Props) {
  const total = home + draw + away || 1
  const width = (p: number) => `${(p / total) * 100}%`
  const description = `${homeLabel} win ${pct(home)}, draw ${pct(draw)}, ${awayLabel} win ${pct(away)}`
  return (
    <div>
      <div
        role="img"
        aria-label={description}
        className="flex h-3 w-full overflow-hidden rounded-full bg-page"
      >
        <div className="bg-primary" style={{ width: width(home) }} />
        <div className="bg-draw" style={{ width: width(draw) }} />
        <div className="bg-pink" style={{ width: width(away) }} />
      </div>
      <dl className="mt-1.5 grid grid-cols-3 text-xs">
        <div>
          <dt className="truncate font-semibold text-primary">{homeLabel}</dt>
          <dd className="text-sm font-bold tabular-nums">{pct(home)}</dd>
        </div>
        <div className="text-center">
          <dt className="font-semibold text-muted">Draw</dt>
          <dd className="text-sm font-bold tabular-nums">{pct(draw)}</dd>
        </div>
        <div className="text-right">
          <dt className="truncate font-semibold text-pink">{awayLabel}</dt>
          <dd className="text-sm font-bold tabular-nums">{pct(away)}</dd>
        </div>
      </dl>
    </div>
  )
}
