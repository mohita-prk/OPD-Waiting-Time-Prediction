import { num, pct, signed } from './format'
import type { ChampionBlock, ConceptDrift, DataDrift, DriftPanel, Operational, Performance, TargetDrift, Verdict } from './types'
import { DataTable, Tile, Tiles } from './ui'

// Views of the monitoring block. They are used by the shared outputs panel (drift and champion sections) and by the
// Monitoring tab (verdict, performance, operational). Colour is never the only signal: every status carries its word.

const GLYPH: Record<string, string> = { stable: '✓', warn: '!', alert: '▲', insufficient: '–', unavailable: '–' }

export function StatusChip({ status, note }: { status: string; note?: string }) {
  return (
    <span className={`hx-status hx-status-${status}`}>
      <span aria-hidden="true">{GLYPH[status] ?? '–'}</span> {status}
      {note ? ` (${note})` : ''}
    </span>
  )
}

const psi3 = (value: number | null | undefined) => (value === null || value === undefined ? '—' : value.toFixed(3))

function DataDriftView({ drift }: { drift: DataDrift }) {
  if (!drift.available) {
    return <p className="hx-muted">Data drift was not checked: {drift.reason ?? 'no reference rows'}</p>
  }
  const { psi_warn: warn, psi_alert: alert } = drift.thresholds
  return (
    <>
      <p className="hx-muted">
        Bands: stable below {warn.toFixed(2)}; warn from {warn.toFixed(2)} to below {alert.toFixed(2)}; alert at {alert.toFixed(2)} or more.
        Overall: <StatusChip status={drift.status} /> (highest PSI {psi3(drift.max_psi)}
        {drift.max_psi_feature ? ` on ${drift.max_psi_feature}` : ''}).
      </p>
      <DataTable
        caption="PSI per feature: the run's rows against the reference rows"
        head={['Feature', 'PSI', 'Band', 'Share outside the reference range', 'Drift test (second opinion)']}
        rows={drift.features.map((f) => [
          f.feature,
          psi3(f.psi),
          <StatusChip key={f.feature} status={f.status} note={f.status_basis === 'chi2' ? 'chi-squared test, no PSI' : undefined} />,
          f.out_of_range === null ? '—' : pct(f.out_of_range),
          `${f.test}: ${f.test_flagged ? 'flagged' : 'not flagged'}${f.p_adjusted === null ? '' : `, adjusted p ${f.p_adjusted.toFixed(3)}`}`,
        ])}
      />
      <p className="hx-muted">{drift.band_rule}</p>
    </>
  )
}

function TargetDriftView({ target }: { target: TargetDrift }) {
  if (!target.available) return <p className="hx-muted">Target drift was not checked: {target.reason ?? 'no reference waits'}</p>
  return (
    <>
      <Tiles>
        <Tile label="PSI of the wait" value={psi3(target.psi)} hint="Population stability index of the actual waits against the reference waits" />
        <Tile label="Reference median wait" value={`${num(target.reference?.median)} min`} />
        <Tile label="This run's median wait" value={`${num(target.current?.median)} min`} />
      </Tiles>
      <p className="hx-muted">
        Status: <StatusChip status={target.status} /> (same bands as the features: warn from {target.thresholds.psi_warn.toFixed(2)}, alert from{' '}
        {target.thresholds.psi_alert.toFixed(2)}).
      </p>
    </>
  )
}

function ConceptDriftView({ concept }: { concept: ConceptDrift }) {
  const worst = concept.worst_segment
  return (
    <>
      <p className="hx-worst" data-testid="worst-segment">
        <strong>Worst segment:</strong> {concept.worst_note}
        {worst && (worst.flagged ? ' It is flagged.' : ' It is not flagged.')}
      </p>
      <p className="hx-muted">
        Overall: {concept.overall.n} rows, MAE {num(concept.overall.mae, 2)} min, bias {concept.overall.bias === null ? '—' : `${signed(concept.overall.bias)} min`}.{' '}
        {concept.flag_rule}
      </p>
      <div className="hx-table-wrap">
        <table className="hx-table">
          <caption>Error by segment (bias is predicted minus actual; negative means told too short)</caption>
          <thead>
            <tr>
              {['Segment', 'Rows', 'MAE (min)', 'Bias (min)', 'Times the overall MAE', 'Marker'].map((head) => (
                <th key={head} scope="col">{head}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {concept.segments.map((s) => {
              const isWorst = worst !== null && s.group === worst.group && s.name === worst.name
              return (
                <tr key={`${s.group}-${s.name}`} className={isWorst ? 'hx-row-worst' : undefined} data-worst={isWorst ? 'true' : undefined}>
                  <th scope="row">{s.label}</th>
                  <td>{s.n}</td>
                  <td>{s.mae === null ? '—' : s.mae.toFixed(2)}</td>
                  <td>{s.bias === null ? '—' : signed(s.bias)}</td>
                  <td>{s.ratio === null ? '—' : `${s.ratio.toFixed(2)}×`}</td>
                  <td>
                    {isWorst && <span className="hx-status hx-status-worst">Worst segment</span>}{' '}
                    {s.flagged && <span className="hx-status hx-status-alert"><span aria-hidden="true">▲</span> Flagged</span>}
                    {!s.enough && <span className="hx-muted">too few rows (under {concept.min_n})</span>}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
      <p className="hx-muted">{concept.queue_rule} {concept.weekend_rule}</p>
    </>
  )
}

export function DriftView({ drift }: { drift: DriftPanel }) {
  return (
    <div className="hx-drift">
      <h3>Data drift (the inputs)</h3>
      <DataDriftView drift={drift.data_drift} />
      <h3>Target drift (the waits)</h3>
      <TargetDriftView target={drift.target_drift} />
      <h3>Concept drift (the errors by segment)</h3>
      <ConceptDriftView concept={drift.concept_drift} />
    </div>
  )
}

export function ChampionView({ champion }: { champion: ChampionBlock }) {
  const { champion: a, challenger: b, significance: sig, retrain, gate } = champion
  const keep = champion.decision === 'keep'
  const margin = champion.thresholds.underestimate_margin_min
  return (
    <div className="hx-champion">
      <p className={`hx-decision hx-decision-${champion.decision}`} data-testid="champion-decision">
        <span aria-hidden="true">{keep ? '■' : '▲'}</span> Decision: {keep ? 'KEEP the champion' : 'PROMOTE the challenger'}
      </p>
      <DataTable
        caption="Champion and challenger on the same rows"
        head={['Measure', 'Champion', 'Challenger']}
        rows={[
          ['Average error (MAE, min)', num(a.mae, 2), num(b.mae, 2)],
          ['Bias (min)', signed(a.bias), signed(b.bias)],
          [`Told ${String(margin)}+ min too short`, pct(a.underestimation_rate), pct(b.underestimation_rate)],
          ['80% range covered', pct(a.coverage), pct(b.coverage)],
        ]}
      />
      <p>
        MAE difference (challenger minus champion): {signed(sig.delta)} min, 95% interval [{signed(sig.ci_low)}, {signed(sig.ci_high)}], verdict {sig.verdict}.
      </p>
      <h3>Rule used</h3>
      <p>{champion.rule}</p>
      <ul className="hx-reasons">
        {gate.reasons.map((reason) => (
          <li key={reason}>{reason}</li>
        ))}
      </ul>
      <h3>Retrain decision</h3>
      <p data-testid="retrain-decision" className={`hx-retrain hx-retrain-${retrain.retrain ? 'yes' : 'no'}`}>
        <strong>{retrain.retrain ? 'Retrain recommended' : 'No retrain triggered'}</strong>
        {retrain.reasons.length > 0 ? `: ${retrain.reasons.join('; ')}` : '.'}
      </p>
      <p className="hx-muted">{retrain.rule}</p>
      <details className="hx-advanced">
        <summary>Decision record (not saved anywhere)</summary>
        <dl className="hx-fixed">
          <div><dt>Run ID</dt><dd>{champion.decision_record.run_id ?? '—'}</dd></div>
          <div><dt>Decision</dt><dd>{champion.decision_record.decision}</dd></div>
          <div><dt>Versions</dt><dd>{Object.entries(champion.decision_record.versions).map(([k, v]) => `${k}: ${v}`).join(' · ')}</dd></div>
        </dl>
      </details>
    </div>
  )
}

function Icon({ decision }: { decision: 'keep' | 'promote' }) {
  return (
    <svg className="hx-verdict-icon" viewBox="0 0 24 24" width="32" height="32" aria-hidden="true" focusable="false">
      {decision === 'keep' ? (
        <path d="M12 3l8 3v6c0 4.5-3.2 8-8 9-4.8-1-8-4.5-8-9V6l8-3zm-1.2 12.2l5-5-1.4-1.4-3.6 3.6-1.6-1.6-1.4 1.4 3 3z" fill="currentColor" />
      ) : (
        <path d="M12 3l7 8h-4v9h-6v-9H5l7-8z" fill="currentColor" />
      )}
    </svg>
  )
}

export function VerdictBanner({ verdict }: { verdict: Verdict }) {
  return (
    <section className={`hx-verdict hx-verdict-${verdict.decision}`} aria-label="Verdict" data-testid="verdict">
      <div className="hx-verdict-head">
        <Icon decision={verdict.decision} />
        <h2>{verdict.headline}</h2>
      </div>
      <ul>
        {verdict.why.map((line) => (
          <li key={line}>{line}</li>
        ))}
      </ul>
      <h3>What to watch</h3>
      <ul>
        {verdict.watch.map((line) => (
          <li key={line}>{line}</li>
        ))}
      </ul>
    </section>
  )
}

export function PerformanceCard({ performance: p }: { performance: Performance }) {
  return (
    <section className="hx-section" aria-labelledby="perf-title">
      <h2 id="perf-title">Performance</h2>
      <Tiles>
        <Tile label="Average error (MAE)" value={`${num(p.mae, 2)} min`} />
        <Tile label="95% interval of the MAE" value={`${num(p.ci_low, 2)} to ${num(p.ci_high, 2)} min`} hint="Day-block bootstrap" />
        <Tile label="Median error" value={`${num(p.median_abs_error, 2)} min`} />
        <Tile label="Bias" value={`${signed(p.bias)} min`} />
        <Tile label="Rows / days" value={`${p.n} / ${p.n_days}`} />
      </Tiles>
      <p className="hx-muted">{p.ci_note}</p>
    </section>
  )
}

export function OperationalCard({ operational: o }: { operational: Operational }) {
  const health = o.health
  return (
    <section className="hx-section" aria-labelledby="ops-title">
      <h2 id="ops-title">Operational</h2>
      <Tiles>
        <Tile label="Latency median (p50)" value={o.latency ? `${num(o.latency.p50_ms)} ms` : 'not measured'} />
        <Tile label="Latency slowest 5% (p95)" value={o.latency ? `${num(o.latency.p95_ms)} ms` : 'not measured'} />
        <Tile label="Rows per second" value={o.latency ? num(o.latency.rows_per_s) : 'not measured'} />
        <Tile label="Error rate" value={o.error_rate === null ? 'not measured' : pct(o.error_rate)} hint="Rows whose prediction raised / rows" />
        <Tile label="Health" value={`${health.ready ? 'ready' : 'not ready'} (${health.status})`} />
        <Tile label="Model version" value={health.model_version ?? '—'} />
        <Tile label="Database" value={health.database} />
        {o.challenger_health && <Tile label="Challenger" value={`${o.challenger_health.ready ? 'ready' : 'not ready'} (${o.challenger_health.status})`} />}
      </Tiles>
      <p className="hx-muted">{o.note}</p>
    </section>
  )
}
