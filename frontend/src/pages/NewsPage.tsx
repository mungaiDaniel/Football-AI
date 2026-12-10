import { useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import type { ClubInjuries, InjuredPlayer } from '../api/types'
import QueryState from '../components/QueryState'
import TeamCrest from '../components/TeamCrest'
import { useHeadlinesNews, useInjuriesNews } from '../hooks/useNews'
import { ukDate, ukDateTime } from '../lib/format'

const STATUS_STYLE: Record<string, string> = {
  i: 'bg-red-100 text-red-900',
  d: 'bg-amber-100 text-amber-900',
  s: 'bg-slate-200 text-slate-800',
}

type Tab = 'injuries' | 'headlines'

function ClubFilter({
  clubs,
  value,
  onChange,
}: {
  clubs: { team_id: number; team: string }[]
  value: number | undefined
  onChange: (id: number | undefined) => void
}) {
  return (
    <label className="flex items-center gap-2 text-sm font-medium text-muted">
      Club
      <select
        value={value ?? ''}
        onChange={(e) => onChange(e.target.value ? Number(e.target.value) : undefined)}
        className="rounded-xl border border-primary/20 bg-white px-3 py-1.5 text-sm text-ink"
      >
        <option value="">All clubs</option>
        {clubs.map((c) => (
          <option key={c.team_id} value={c.team_id}>
            {c.team}
          </option>
        ))}
      </select>
    </label>
  )
}

function PlayerRow({ p }: { p: InjuredPlayer }) {
  const chance = p.chance_this_round != null ? `${p.chance_this_round}% chance of playing` : 'Chance of playing not given'
  return (
    <li className={`py-2 ${p.recently_changed ? '-mx-2 rounded-xl bg-accent/15 px-2' : ''}`}>
      <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5">
        <span className="font-medium">{p.name}</span>
        <span className="text-xs text-muted">{p.position}</span>
        <span className={`rounded-full px-2 py-0.5 text-xs font-semibold ${STATUS_STYLE[p.status] ?? 'bg-slate-100'}`}>
          {p.status_label}
        </span>
        <span className="text-xs font-semibold text-muted">{chance}</span>
        {p.recently_changed && (
          <span className="rounded-full bg-accent px-2 py-0.5 text-xs font-bold text-primary">Changed in the last 48 hours</span>
        )}
      </div>
      {p.news && <p className="text-sm">{p.news}</p>}
      <p className="text-xs text-muted">
        {p.status_changed_at ? `Status changed ${ukDateTime(p.status_changed_at)}` : `Unchanged since we began tracking`}
        {p.news_added && ` · news written ${ukDateTime(p.news_added)}`}
        {` · last update seen ${ukDateTime(p.last_change_at)}`}
      </p>
    </li>
  )
}

function ClubCard({ club }: { club: ClubInjuries }) {
  return (
    <section className="rounded-2xl bg-white p-4 shadow-card" aria-label={club.team}>
      <div className="mb-1 flex items-center gap-3">
        <TeamCrest name={club.team} shortName={club.short_name} crestUrl={club.crest_url} size="md" />
        <h3 className="text-lg text-primary">{club.team}</h3>
        <span className="text-xs font-semibold text-muted">{club.players.length} listed</span>
      </div>
      {club.players.length === 0 ? (
        <p className="py-1 text-sm text-muted">No injured, doubtful or suspended players listed.</p>
      ) : (
        <ul className="divide-y divide-primary/10">
          {club.players.map((p) => (
            <PlayerRow key={p.player_id} p={p} />
          ))}
        </ul>
      )}
    </section>
  )
}

function Injuries({ teamId, onTeam }: { teamId: number | undefined; onTeam: (id: number | undefined) => void }) {
  const query = useInjuriesNews()
  const d = query.data
  const clubs = d?.clubs.filter((c) => teamId === undefined || c.team_id === teamId) ?? []
  const changed = d?.clubs.reduce((n, c) => n + c.players.filter((p) => p.recently_changed).length, 0) ?? 0
  return (
    <QueryState isPending={query.isPending} error={query.error}>
      {d && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <ClubFilter clubs={d.clubs} value={teamId} onChange={onTeam} />
            <p className="text-xs text-muted">
              {d.as_of ? `Fantasy Premier League snapshot of ${ukDateTime(d.as_of)}` : 'No snapshot yet'}
              {' · '}
              {changed} player{changed === 1 ? '' : 's'} changed status in the last {d.highlight_hours} hours (highlighted)
            </p>
          </div>
          {clubs.map((c) => (
            <ClubCard key={c.team_id} club={c} />
          ))}
        </div>
      )}
    </QueryState>
  )
}

function Headlines({ teamId, onTeam }: { teamId: number | undefined; onTeam: (id: number | undefined) => void }) {
  const query = useHeadlinesNews(teamId)
  const clubs = useInjuriesNews().data?.clubs ?? []
  const d = query.data
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <ClubFilter clubs={clubs} value={teamId} onChange={onTeam} />
        {d?.latest_fetch && <p className="text-xs text-muted">Headlines fetched {ukDateTime(d.latest_fetch)}</p>}
      </div>
      <QueryState isPending={query.isPending} error={query.error}>
        {d && d.articles.length === 0 && (
          <p className="text-sm text-muted">No headlines stored yet. Run the refresh to fetch them (needs a Guardian API key).</p>
        )}
        {d && d.articles.length > 0 && (
          <ul className="space-y-2">
            {d.articles.map((a) => (
              <li key={a.url + a.team_id} className="flex items-start gap-3 rounded-2xl bg-white p-3 shadow-card">
                <TeamCrest name={a.team} shortName={a.short_name} crestUrl={a.crest_url} size="sm" />
                <div className="min-w-0">
                  <a href={a.url} target="_blank" rel="noreferrer noopener" className="font-medium text-primary hover:underline">
                    {a.title}
                  </a>
                  <p className="text-xs text-muted">
                    {a.team} · The Guardian · {ukDate(a.published)}
                  </p>
                </div>
              </li>
            ))}
          </ul>
        )}
      </QueryState>
    </div>
  )
}

/** Warns when the latest FPL download failed, with the date of the last good one. */
function SnapshotWarning() {
  const snapshot = useInjuriesNews().data?.snapshot
  if (!snapshot || snapshot.ok) return null
  return (
    <p role="alert" className="rounded-2xl bg-amber-100 px-4 py-3 text-sm font-semibold text-amber-900 shadow-card">
      Injury and suspension data may be out of date: the latest download from Fantasy Premier League failed.{' '}
      {snapshot.last_success
        ? `Last successful snapshot: ${ukDateTime(snapshot.last_success)}.`
        : 'No successful snapshot has been recorded.'}
      {snapshot.error && <span className="block text-xs font-normal">{snapshot.error}</span>}
    </p>
  )
}

export default function NewsPage() {
  const [params, setParams] = useSearchParams()
  const tab: Tab = params.get('tab') === 'headlines' ? 'headlines' : 'injuries'
  const [teamId, setTeamId] = useState<number | undefined>(undefined)
  const tabs: { id: Tab; label: string }[] = [
    { id: 'injuries', label: 'Injuries and suspensions' },
    { id: 'headlines', label: 'Headlines' },
  ]
  return (
    <section className="space-y-4">
      <h2 className="text-3xl text-primary">News</h2>
      <p className="rounded-2xl bg-white px-4 py-2 text-sm text-muted shadow-card">
        Shown for context. Tested in the backtest and not used by the model.
      </p>
      <SnapshotWarning />
      <div role="tablist" aria-label="News" className="flex gap-1 border-b border-primary/15">
        {tabs.map((t) => (
          <button
            key={t.id}
            role="tab"
            type="button"
            aria-selected={tab === t.id}
            onClick={() => setParams(t.id === 'injuries' ? {} : { tab: t.id })}
            className={`-mb-px border-b-[3px] px-3 py-2 text-sm font-semibold ${
              tab === t.id ? 'border-accent text-primary' : 'border-transparent text-muted hover:text-primary'
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>
      <div role="tabpanel">
        {tab === 'injuries' ? <Injuries teamId={teamId} onTeam={setTeamId} /> : <Headlines teamId={teamId} onTeam={setTeamId} />}
      </div>
    </section>
  )
}
