import type { LiveRecord } from '../api/types'
import { ukDate } from './format'

/** The sentence shown while no live prediction has been scored yet. */
export function pendingText(record: Pick<LiveRecord, 'started'> | undefined): string {
  return `Live record starts ${record?.started ? ukDate(record.started) : '9 Dec 2026'}, first results pending`
}
