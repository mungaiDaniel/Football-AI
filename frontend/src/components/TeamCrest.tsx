import { useState } from 'react'

export type CrestSize = 'sm' | 'md' | 'lg'

const SIZES: Record<CrestSize, { box: string; px: number; text: string }> = {
  sm: { box: 'h-7 w-7', px: 28, text: 'text-[9px]' },
  md: { box: 'h-10 w-10', px: 40, text: 'text-xs' },
  lg: { box: 'h-14 w-14', px: 56, text: 'text-base' },
}

interface Props {
  name: string
  shortName?: string | null
  /** Image URL from the API. Missing or broken -> a purple circle with the short name. */
  crestUrl?: string | null
  size?: CrestSize
  /** True when the team name is written next to the crest (the usual case). */
  decorative?: boolean
}

/** Three letters for the fallback badge: the short name, else the first letters of the name. */
function abbreviation(name: string, shortName?: string | null): string {
  const source = shortName?.trim() || name.replace(/[^A-Za-z]/g, '')
  return source.slice(0, 3).toUpperCase()
}

/**
 * A team's crest exactly as served by the API (we never draw or recreate crests).
 * Lazy-loaded; if the URL is missing or fails to load, shows a purple circle with the
 * team's 3-letter short name instead.
 */
export default function TeamCrest({
  name,
  shortName,
  crestUrl,
  size = 'md',
  decorative = true,
}: Props) {
  const [failedUrl, setFailedUrl] = useState<string | null>(null)
  const { box, px, text } = SIZES[size]

  if (crestUrl && failedUrl !== crestUrl) {
    return (
      <img
        src={crestUrl}
        alt={decorative ? '' : `${name} crest`}
        width={px}
        height={px}
        loading="lazy"
        decoding="async"
        referrerPolicy="no-referrer"
        onError={() => setFailedUrl(crestUrl)}
        className={`${box} shrink-0 object-contain`}
      />
    )
  }

  return (
    <span
      {...(decorative ? { 'aria-hidden': true } : { role: 'img', 'aria-label': name })}
      className={`${box} ${text} inline-flex shrink-0 select-none items-center justify-center rounded-full bg-primary font-bold tracking-wide text-white`}
    >
      {abbreviation(name, shortName)}
    </span>
  )
}
