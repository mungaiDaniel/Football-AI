import type { BookOdds, MarketLine } from '../api/types'
import { signedLine } from './format'

export interface Teams {
  home: string
  away: string
  homeShort: string
  awayShort: string
}

export interface MarketRowView {
  key: string
  label: string
  probability: number
  fairOdds: number | null
  /** Probability the stake is refunded (Asian handicap and draw no bet only). */
  push?: number
  /** Bookmaker decimal odds, when we hold a price for exactly this selection. */
  book?: number
}

export interface SectionView {
  title: string
  note?: string
  rows: MarketRowView[]
}

export interface GroupView {
  id: string
  label: string
  sections: SectionView[]
}

interface SectionSpec {
  title: string
  market: string
  push?: string
  note?: string
}

const GROUPS: { id: string; label: string; sections: SectionSpec[] }[] = [
  {
    id: 'result',
    label: 'Result',
    sections: [
      { title: 'Match result (1X2)', market: '1x2' },
      { title: 'Double chance', market: 'double_chance' },
      {
        title: 'Draw no bet',
        market: 'dnb',
        push: 'dnb_push',
        note: 'A draw refunds the stake, so fair odds allow for the push.',
      },
      { title: 'Winning margin', market: 'winning_margin' },
    ],
  },
  {
    id: 'goals',
    label: 'Goals',
    sections: [
      { title: 'Total goals over / under', market: 'total_goals_ou' },
      { title: 'Exact total goals', market: 'exact_total_goals' },
      { title: 'Home team goals', market: 'home_goals_ou' },
      { title: 'Away team goals', market: 'away_goals_ou' },
      { title: 'Result and over / under 2.5', market: 'result_ou25' },
    ],
  },
  {
    id: 'btts',
    label: 'Both teams',
    sections: [
      { title: 'Both teams to score', market: 'btts' },
      { title: 'Result and both teams to score', market: 'result_btts' },
      { title: 'Clean sheet', market: 'clean_sheet' },
      { title: 'Win to nil', market: 'win_to_nil' },
    ],
  },
  {
    id: 'handicaps',
    label: 'Handicaps',
    sections: [
      {
        title: 'Asian handicap',
        market: 'ah',
        push: 'ah_push',
        note: 'Quarter lines split the stake over two half lines. A push refunds the stake.',
      },
      { title: 'European handicap (three-way)', market: 'eh' },
    ],
  },
  {
    id: 'score',
    label: 'Correct score',
    sections: [{ title: 'Correct score (full time)', market: 'correct_score' }],
  },
  {
    id: 'ht',
    label: 'Half-time',
    sections: [
      { title: 'Half-time result', market: 'ht_1x2' },
      { title: 'First-half goals over / under', market: 'ht_goals_ou' },
    ],
  },
  {
    id: 'htft',
    label: 'HT/FT',
    sections: [{ title: 'Half-time / full-time', market: 'htft' }],
  },
]

const RESULT_WORD: Record<string, (t: Teams) => string> = {
  home: (t) => `${t.home} win`,
  draw: () => 'Draw',
  away: (t) => `${t.away} win`,
}

/** Human label for one market selection. */
export function selectionLabel(market: string, row: MarketLine, t: Teams): string {
  const { selection: s, line } = row
  const ou = (side: string, prefix = '') =>
    `${prefix}${side === 'over' ? 'Over' : 'Under'} ${line}`
  switch (market) {
    case '1x2':
    case 'ht_1x2':
      return RESULT_WORD[s]?.(t) ?? s
    case 'double_chance':
      return { '1X': `${t.home} or draw`, '12': `${t.home} or ${t.away}`, X2: `Draw or ${t.away}` }[s] ?? s
    case 'dnb':
      return s === 'home' ? t.home : t.away
    case 'winning_margin': {
      if (s === 'draw') return 'Draw'
      const [side, , n] = s.split('_')
      return `${side === 'home' ? t.home : t.away} by ${n}`
    }
    case 'total_goals_ou':
    case 'ht_goals_ou':
      return ou(s)
    case 'home_goals_ou':
      return ou(s, `${t.home} `)
    case 'away_goals_ou':
      return ou(s, `${t.away} `)
    case 'exact_total_goals':
      return s === '6+' ? '6 or more goals' : `${s} ${s === '1' ? 'goal' : 'goals'}`
    case 'btts':
      return s === 'yes' ? 'Yes' : 'No'
    case 'result_btts': {
      const [r, b] = s.split('&')
      return `${RESULT_WORD[r]?.(t) ?? r} and ${b === 'yes' ? 'both score' : 'not both'}`
    }
    case 'result_ou25': {
      const [r, o] = s.split('&')
      return `${RESULT_WORD[r]?.(t) ?? r} and ${o === 'over' ? 'over' : 'under'} 2.5`
    }
    case 'clean_sheet': {
      const [side, yn] = s.split('_')
      return `${side === 'home' ? t.home : t.away} ${yn === 'yes' ? 'keep a clean sheet' : 'concede'}`
    }
    case 'win_to_nil':
      return `${s === 'home' ? t.home : t.away} win to nil`
    case 'ah':
      return s === 'home'
        ? `${t.home} ${signedLine(line ?? 0)}`
        : `${t.away} ${signedLine(-(line ?? 0))}`
    case 'eh': {
      const h = signedLine(line ?? 0)
      if (s === 'home') return `${t.home} ${h}`
      if (s === 'draw') return `Draw (${t.home} ${h})`
      return `${t.away} (v ${t.home} ${h})`
    }
    case 'correct_score':
      return s === 'any_other' ? 'Any other score' : s
    case 'htft': {
      const part = (c: string) => (c === 'H' ? t.homeShort : c === 'A' ? t.awayShort : 'Draw')
      const [a, b] = s.split('/')
      return `${part(a)} / ${part(b)}`
    }
    default:
      return line == null ? s : `${s} ${line}`
  }
}

/** Preferred bookmaker price set for a market: average closing, then average pre-match, then others. */
export function pickBook(odds: BookOdds[], market: string): BookOdds | undefined {
  const order = ['avg', 'b365', 'max', 'pinnacle']
  const rows = odds.filter((o) => o.market === market)
  const rank = (o: BookOdds) => {
    const b = order.indexOf(o.bookmaker)
    return (o.timing === 'closing' ? 0 : 10) + (b < 0 ? 5 : b)
  }
  return [...rows].sort((a, b) => rank(a) - rank(b))[0]
}

/** Human description of whose odds are shown, e.g. "average closing odds". */
export function bookLabel(o: BookOdds): string {
  const who: Record<string, string> = { avg: 'average', max: 'highest', b365: 'Bet365', pinnacle: 'Pinnacle' }
  return `${who[o.bookmaker] ?? o.bookmaker} ${o.timing === 'closing' ? 'closing' : 'pre-match'} odds`
}

/** The bookmaker's decimal price for one of our selections, if the stored odds cover it. */
function bookPrice(market: string, row: MarketLine, odds: BookOdds[]): number | undefined {
  const near = (a: number | null, b: number | null) => a != null && b != null && Math.abs(a - b) < 1e-9
  let price: number | null | undefined
  if (market === '1x2') {
    const o = pickBook(odds, '1x2')
    price = o && { home: o.price_1, draw: o.price_x, away: o.price_2 }[row.selection]
  } else if (market === 'total_goals_ou' && near(row.line, 2.5)) {
    const o = pickBook(odds, 'ou25')
    price = o && (row.selection === 'over' ? o.price_1 : o.price_2)
  } else if (market === 'ah') {
    const o = pickBook(odds, 'ah')
    if (o && near(row.line, o.line)) price = row.selection === 'home' ? o.price_1 : o.price_2
  }
  return price ?? undefined
}

/** Which bookmaker row feeds the "Bookmaker" column of a section (for the footnote). */
export function sectionBook(market: string, odds: BookOdds[]): BookOdds | undefined {
  if (market === '1x2') return pickBook(odds, '1x2')
  if (market === 'total_goals_ou') return pickBook(odds, 'ou25')
  if (market === 'ah') return pickBook(odds, 'ah')
  return undefined
}

/** Arrange the API's markets into tab groups, sections and labelled rows. */
export function buildGroups(
  markets: Record<string, MarketLine[]>,
  odds: BookOdds[],
  teams: Teams,
): GroupView[] {
  return GROUPS.map((g) => ({
    id: g.id,
    label: g.label,
    sections: g.sections
      .filter((s) => markets[s.market]?.length)
      .map((s) => {
        const pushes = s.push ? markets[s.push] ?? [] : []
        return {
          title: s.title,
          note: s.note,
          rows: markets[s.market].map((row, i) => ({
            key: `${s.market}-${i}`,
            label: selectionLabel(s.market, row, teams),
            probability: row.probability,
            fairOdds: row.fair_odds,
            push: s.push
              ? pushes.find((p) => p.selection === row.selection && p.line === row.line)?.probability
              : undefined,
            book: bookPrice(s.market, row, odds),
          })),
        }
      }),
  })).filter((g) => g.sections.length > 0)
}
