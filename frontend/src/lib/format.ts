const UK = 'Europe/London'

/** A probability (0-1) as a percentage to 1 decimal place, e.g. 0.4532 -> "45.3%". */
export function pct(p: number | null | undefined): string {
  return p == null || Number.isNaN(p) ? '–' : `${(p * 100).toFixed(1)}%`
}

/** Decimal odds to 2 places; null (impossible outcome) shows a dash. */
export function odds(value: number | null | undefined): string {
  return value == null || Number.isNaN(value) ? '–' : value.toFixed(2)
}

/** A metric to a fixed number of decimals (default 4, as RPS differences are small). */
export function num(value: number | null | undefined, digits = 4): string {
  return value == null || Number.isNaN(value) ? '–' : value.toFixed(digits)
}

/** Signed number, e.g. +0.0076 / -0.0012. */
export function signed(value: number | null | undefined, digits = 4): string {
  if (value == null || Number.isNaN(value)) return '–'
  return `${value >= 0 ? '+' : '−'}${Math.abs(value).toFixed(digits)}`
}

/** A line such as an Asian handicap with an explicit sign: -1.5 -> "−1.5", 0.5 -> "+0.5". */
export function signedLine(line: number): string {
  if (line === 0) return '0'
  return `${line > 0 ? '+' : '−'}${Math.abs(line)}`
}

const timeFmt = new Intl.DateTimeFormat('en-GB', { timeZone: UK, hour: '2-digit', minute: '2-digit' })
const dateFmt = new Intl.DateTimeFormat('en-GB', {
  timeZone: UK,
  day: 'numeric',
  month: 'short',
  year: 'numeric',
})
const longDateFmt = new Intl.DateTimeFormat('en-GB', {
  timeZone: UK,
  weekday: 'long',
  day: 'numeric',
  month: 'long',
})
const dateTimeFmt = new Intl.DateTimeFormat('en-GB', {
  timeZone: UK,
  day: 'numeric',
  month: 'short',
  year: 'numeric',
  hour: '2-digit',
  minute: '2-digit',
  timeZoneName: 'short',
})

/** UK clock time (GMT/BST aware) of an ISO instant, e.g. "15:00". */
export const ukTime = (iso: string) => timeFmt.format(new Date(iso))

/** UK date of an ISO instant or a plain YYYY-MM-DD date: "9 Dec 2026". */
export const ukDate = (iso: string) =>
  dateFmt.format(/^\d{4}-\d{2}-\d{2}$/.test(iso) ? new Date(`${iso}T12:00:00Z`) : new Date(iso))

/** "Saturday 12 December". */
export const ukLongDate = (iso: string) => longDateFmt.format(new Date(iso))

/** UK date and time with the zone: "9 Dec 2026, 13:20 GMT". */
export const ukDateTime = (iso: string) => dateTimeFmt.format(new Date(iso))

/** "2025-2026" -> "2025/26". */
export const seasonLabel = (season: string) => {
  const [a, b] = season.split('-')
  return b ? `${a}/${b.slice(2)}` : season
}
