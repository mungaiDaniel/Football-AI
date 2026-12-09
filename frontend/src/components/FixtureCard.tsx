import type { Fixture } from '../api/types'
import TeamCrest from './TeamCrest'

const timeLabel = new Intl.DateTimeFormat('en-GB', {
  timeZone: 'Europe/London',
  hour: '2-digit',
  minute: '2-digit',
})

function Side({ name, short, crest }: { name: string; short: string | null; crest: string | null }) {
  return (
    <div className="flex min-w-0 flex-col items-center gap-2 text-center">
      <TeamCrest name={name} shortName={short} crestUrl={crest} size="lg" />
      <span className="text-sm font-semibold leading-tight">{name}</span>
    </div>
  )
}

/** One upcoming match: crests either side, UK kick-off time in the middle. */
export default function FixtureCard({ fixture: f }: { fixture: Fixture }) {
  return (
    <li className="rounded-2xl border-t-2 border-t-accent bg-white p-4 shadow-card">
      <div className="grid grid-cols-[1fr_auto_1fr] items-center gap-2">
        <Side name={f.home_team} short={f.home_short_name} crest={f.home_crest_url} />
        <div className="text-center">
          <div className="text-xl font-extrabold tabular-nums text-primary">
            {f.kickoff_utc ? timeLabel.format(new Date(f.kickoff_utc)) : 'TBC'}
          </div>
          <div className="text-xs font-medium text-muted">UK time</div>
        </div>
        <Side name={f.away_team} short={f.away_short_name} crest={f.away_crest_url} />
      </div>
    </li>
  )
}
