import type { LiveRecord } from '../api/types'
import { useLiveRecord } from '../hooks/usePredictions'
import { num, signed, ukDate } from '../lib/format'
import QueryState from './QueryState'

function Column({ title, subtitle, record }: { title: string; subtitle: string; record: LiveRecord | null | undefined }) {
  return (
    <div className="rounded-xl bg-page px-3 py-2">
      <h4 className="text-sm font-bold text-primary">{title}</h4>
      <p className="text-xs text-muted">{subtitle}</p>
      {record ? (
        <dl className="mt-2 grid grid-cols-2 gap-x-3 gap-y-1 text-sm">
          <dt className="text-muted">Started</dt>
          <dd className="text-right tabular-nums">{record.started ? ukDate(record.started) : '–'}</dd>
          <dt className="text-muted">Predicted</dt>
          <dd className="text-right tabular-nums">{record.predictions_made}</dd>
          <dt className="text-muted">Scored</dt>
          <dd className="text-right tabular-nums">{record.matches_scored}</dd>
          <dt className="text-muted">Model RPS</dt>
          <dd className="text-right tabular-nums">{num(record.model_rps ?? record.model_rps_all)}</dd>
          <dt className="text-muted">Market RPS</dt>
          <dd className="text-right tabular-nums">{num(record.market_rps)}</dd>
          <dt className="text-muted">Model − market</dt>
          <dd className="text-right tabular-nums">{record.rps_diff != null ? signed(record.rps_diff) : '–'}</dd>
        </dl>
      ) : (
        <p className="mt-2 text-sm text-muted">No record yet.</p>
      )}
    </div>
  )
}

/** Both live records side by side. The challenger is stored and scored only; the app shows the live model. */
export default function ChallengerPanel() {
  const { data, isPending, error } = useLiveRecord()
  const versus = data?.versus
  return (
    <section aria-labelledby="challenger-heading" className="space-y-3 rounded-2xl bg-white p-4 shadow-card">
      <h3 id="challenger-heading" className="text-xl text-primary">
        Challenger
      </h3>
      <QueryState isPending={isPending} error={error}>
        {data && (
          <>
            <p className="text-sm text-muted">
              The shots-on-target model runs alongside the live model. Each is scored from its own first
              stored prediction against the closing line; the app keeps showing the live model.
            </p>
            <div className="grid gap-3 sm:grid-cols-2">
              <Column title="Live model" subtitle="dc_live · Dixon-Coles" record={data} />
              <Column title="Challenger" subtitle="dc_sot_live · + shots-on-target form" record={data.challenger} />
            </div>
            <p role="status" className="rounded-xl bg-page px-3 py-2 text-sm">
              {versus && versus.matches > 0 && versus.rps_diff != null && versus.rps_diff_se != null ? (
                <>
                  Head to head on {versus.matches} shared matches: challenger {num(versus.challenger_rps)} v live{' '}
                  {num(versus.live_rps)} RPS (difference {signed(versus.rps_diff)} ± {num(versus.rps_diff_se)}; negative
                  favours the challenger).
                </>
              ) : (
                (versus?.note ?? 'No head-to-head yet.')
              )}
            </p>
          </>
        )}
      </QueryState>
    </section>
  )
}
