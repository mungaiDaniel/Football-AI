import { useId, useRef, useState } from 'react'
import type { BookOdds, MarketLine } from '../api/types'
import { odds as fmtOdds, pct } from '../lib/format'
import { bookLabel, buildGroups, sectionBook, type SectionView, type Teams } from '../lib/markets'

interface Props {
  markets: Record<string, MarketLine[]>
  bookOdds: BookOdds[]
  teams: Teams
}

const SECTION_MARKET: Record<string, string> = {
  'Match result (1X2)': '1x2',
  'Total goals over / under': 'total_goals_ou',
  'Asian handicap': 'ah',
}

function Section({ section, bookOdds }: { section: SectionView; bookOdds: BookOdds[] }) {
  const hasPush = section.rows.some((r) => r.push != null)
  const hasBook = section.rows.some((r) => r.book != null)
  const book = hasBook ? sectionBook(SECTION_MARKET[section.title] ?? '', bookOdds) : undefined
  return (
    <section className="space-y-1">
      <h4 className="text-base font-extrabold text-primary">{section.title}</h4>
      {section.note && <p className="text-xs text-muted">{section.note}</p>}
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-primary/15 text-left text-xs uppercase tracking-wide text-muted">
              <th scope="col" className="py-1.5 pr-2 font-semibold">Outcome</th>
              <th scope="col" className="px-2 py-1.5 text-right font-semibold">Probability</th>
              {hasPush && <th scope="col" className="px-2 py-1.5 text-right font-semibold">Push</th>}
              <th scope="col" className="px-2 py-1.5 text-right font-semibold">Fair odds</th>
              {hasBook && <th scope="col" className="py-1.5 pl-2 text-right font-semibold">Bookmaker</th>}
            </tr>
          </thead>
          <tbody>
            {section.rows.map((r) => (
              <tr key={r.key} className="border-b border-primary/10 last:border-0">
                <th scope="row" className="py-1.5 pr-2 text-left font-medium">{r.label}</th>
                <td className="px-2 py-1.5 text-right font-bold tabular-nums">{pct(r.probability)}</td>
                {hasPush && (
                  <td className="px-2 py-1.5 text-right tabular-nums text-muted">
                    {r.push != null ? pct(r.push) : ''}
                  </td>
                )}
                <td className="px-2 py-1.5 text-right tabular-nums">{fmtOdds(r.fairOdds)}</td>
                {hasBook && (
                  <td className="py-1.5 pl-2 text-right tabular-nums">{fmtOdds(r.book)}</td>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {book && (
        <p className="text-xs text-muted">
          Bookmaker column: {bookLabel(book)}, which include the bookmaker’s margin. Fair odds have none.
        </p>
      )}
    </section>
  )
}

/** One tab per market group; each section lists probability and fair odds (and bookmaker odds if held). */
export default function MarketTabs({ markets, bookOdds, teams }: Props) {
  const groups = buildGroups(markets, bookOdds, teams)
  const [active, setActive] = useState(groups[0]?.id)
  const base = useId()
  const refs = useRef<Record<string, HTMLButtonElement | null>>({})

  if (groups.length === 0) return <p className="text-muted">No markets stored for this prediction.</p>

  const current = groups.find((g) => g.id === active) ?? groups[0]

  const onKey = (e: React.KeyboardEvent, index: number) => {
    const step = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0
    if (!step && e.key !== 'Home' && e.key !== 'End') return
    e.preventDefault()
    const next = e.key === 'Home' ? 0 : e.key === 'End' ? groups.length - 1 : (index + step + groups.length) % groups.length
    setActive(groups[next].id)
    refs.current[groups[next].id]?.focus()
  }

  return (
    <div>
      <div role="tablist" aria-label="Market groups" className="flex gap-1 overflow-x-auto border-b border-primary/15">
        {groups.map((g, i) => {
          const selected = g.id === current.id
          return (
            <button
              key={g.id}
              ref={(el) => {
                refs.current[g.id] = el
              }}
              type="button"
              role="tab"
              id={`${base}-tab-${g.id}`}
              aria-selected={selected}
              aria-controls={`${base}-panel`}
              tabIndex={selected ? 0 : -1}
              onClick={() => setActive(g.id)}
              onKeyDown={(e) => onKey(e, i)}
              className={`-mb-px whitespace-nowrap border-b-[3px] px-3 py-2 text-sm font-semibold transition-colors hover:bg-primary/5 ${
                selected ? 'border-pink text-primary' : 'border-transparent text-muted'
              }`}
            >
              {g.label}
            </button>
          )
        })}
      </div>
      <div
        role="tabpanel"
        id={`${base}-panel`}
        aria-labelledby={`${base}-tab-${current.id}`}
        tabIndex={0}
        className="space-y-6 pt-4"
      >
        {current.sections.map((s) => (
          <Section key={s.title} section={s} bookOdds={bookOdds} />
        ))}
      </div>
    </div>
  )
}
