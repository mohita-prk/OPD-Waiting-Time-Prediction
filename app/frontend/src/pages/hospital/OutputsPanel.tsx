import { useState, type ReactNode } from 'react'
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts'
import { labDownload } from './api'
import { num, pct, signed } from './format'
import { DriftView, ChampionView } from './MonitorViews'
import { DataTable, Tile, Tiles } from './ui'
import { OUTPUT_SECTIONS, type BandCounts, type BinaryReport, type Panel, type ScatterPoint } from './types'

// ONE component renders the panel of every tab. With no panel yet it renders the empty section anchors that the
// header chips point to; the ids below come from OUTPUT_SECTIONS and exist exactly once per page.

const PREVIEW_ROWS = 50

export { DataTable, Tile, Tiles }

function Section({ id, label, children }: { id: string; label: string; children?: ReactNode }) {
  return (
    <section id={id} className="hx-section" aria-labelledby={`${id}-title`}>
      <h2 id={`${id}-title`}>{label}</h2>
      {children}
    </section>
  )
}

function bandRows(groups: [string, BandCounts][]): ReactNode[][] {
  return groups.map(([name, c]) => [name, c.n, `${c.sure} (${pct(c.sure_share)})`, `${c.unsure} (${pct(c.unsure_share)})`, `${c.wrong} (${pct(c.wrong_share)})`])
}

function BandTable({ caption, groups }: { caption: string; groups: [string, BandCounts][] }) {
  return <DataTable caption={caption} head={['Group', 'Rows', 'Sure', 'Unsure', 'Wrong']} rows={bandRows(groups)} />
}

function BinaryTable({ caption, report }: { caption: string; report: BinaryReport }) {
  const rule = report.direction === 'at_least' ? `actual wait of ${report.threshold_min} min or more` : `actual wait of ${report.threshold_min} min or less`
  return (
    <DataTable
      caption={`${caption} (${rule})`}
      head={['TP', 'FP', 'FN', 'TN', 'Precision', 'Recall', 'F1']}
      rows={[[report.tp, report.fp, report.fn, report.tn, pct(report.precision), pct(report.recall), pct(report.f1)]]}
    />
  )
}

export function ChartBlock({ title, chart, table }: { title: string; chart: ReactNode; table: ReactNode }) {
  const [asTable, setAsTable] = useState(false)
  return (
    <figure className="hx-chart">
      <figcaption>
        <strong>{title}</strong>
        <button type="button" className="hx-btn hx-btn-quiet" aria-pressed={asTable} onClick={() => setAsTable((value) => !value)}>
          {asTable ? 'Show as chart' : 'Show as table'}
        </button>
      </figcaption>
      {asTable ? table : chart}
    </figure>
  )
}

function ScatterTip({ active, payload }: { active?: boolean; payload?: ReadonlyArray<{ payload?: ScatterPoint }> }) {
  const point = payload?.[0]?.payload
  if (!active || !point) return null
  return (
    <div className="hx-tip">
      <div>{point.wing}</div>
      <div>Actual: {num(point.actual)} min</div>
      <div>Predicted: {num(point.estimate)} min</div>
    </div>
  )
}

function Charts({ panel }: { panel: Panel }) {
  const { daily, scatter, scatter_total: total } = panel.charts
  const values = scatter.flatMap((point) => [point.actual, point.estimate])
  const low = values.length ? Math.floor(Math.min(...values)) : 0
  const high = values.length ? Math.ceil(Math.max(...values)) : 1
  return (
    <>
      <ChartBlock
        title="Daily average: actual vs predicted (minutes)"
        chart={
          <div className="hx-chart-box" role="img" aria-label="Line chart of the daily average actual and predicted wait in minutes">
            <ResponsiveContainer width="100%" height={280} initialDimension={{ width: 640, height: 280 }}>
              <LineChart data={daily} margin={{ top: 8, right: 16, bottom: 4, left: 0 }}>
                <CartesianGrid stroke="var(--hx-grid)" vertical={false} />
                <XAxis dataKey="date" tick={{ fontSize: 12 }} minTickGap={24} />
                <YAxis tick={{ fontSize: 12 }} unit=" min" width={64} />
                <Tooltip formatter={(value) => `${num(Number(value))} min`} />
                <Legend />
                <Line type="monotone" dataKey="actual" name="Actual (daily mean)" stroke="var(--hx-series-1)" strokeWidth={2} dot={false} activeDot={{ r: 4 }} />
                <Line type="monotone" dataKey="predicted" name="Predicted (daily mean)" stroke="var(--hx-series-2)" strokeWidth={2} dot={false} activeDot={{ r: 4 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        }
        table={
          <DataTable
            caption="Daily average actual and predicted wait"
            head={['Date', 'Visits', 'Actual (min)', 'Predicted (min)']}
            rows={daily.map((d) => [d.date, d.n, num(d.actual), num(d.predicted)])}
          />
        }
      />
      <ChartBlock
        title={`Actual vs predicted, one point per visit (${scatter.length}${total > scatter.length ? ` of ${total}, evenly sampled` : ''})`}
        chart={
          <div className="hx-chart-box" role="img" aria-label="Scatter chart of actual against predicted wait in minutes, with the line where they are equal">
            <ResponsiveContainer width="100%" height={320} initialDimension={{ width: 640, height: 320 }}>
              <ScatterChart margin={{ top: 8, right: 16, bottom: 20, left: 0 }}>
                <CartesianGrid stroke="var(--hx-grid)" />
                <XAxis type="number" dataKey="actual" name="Actual" domain={[low, high]} tick={{ fontSize: 12 }} label={{ value: 'Actual (min)', position: 'insideBottom', offset: -12, fontSize: 12 }} />
                <YAxis type="number" dataKey="estimate" name="Predicted" domain={[low, high]} tick={{ fontSize: 12 }} width={64} label={{ value: 'Predicted (min)', angle: -90, position: 'insideLeft', fontSize: 12 }} />
                <ZAxis range={[22, 22]} />
                <Tooltip content={<ScatterTip />} cursor={{ strokeDasharray: '3 3' }} />
                <ReferenceLine
                  segment={[{ x: low, y: low }, { x: high, y: high }]}
                  stroke="var(--hx-muted)"
                  strokeDasharray="5 4"
                  label={{ value: 'Perfect prediction (y = x)', position: 'insideTopLeft', fontSize: 12, fill: 'var(--hx-muted)' }}
                />
                <Scatter name="Visits" data={scatter} fill="var(--hx-series-1)" fillOpacity={0.55} />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        }
        table={
          <DataTable
            caption="Points of the scatter chart"
            head={['Wing', 'Actual (min)', 'Predicted (min)']}
            rows={scatter.map((p) => [p.wing, num(p.actual), num(p.estimate)])}
          />
        }
      />
    </>
  )
}

function csvCell(cell: string | number | null): string {
  const text = cell === null ? '' : String(cell)
  return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text
}

/** The panel table as CSV text (used when the tab has no /lab/csv route, so the file is made in the browser). */
function tableToCsv(table: Panel['table']): string {
  return [table.columns, ...table.rows].map((row) => row.map(csvCell).join(',')).join('\n') + '\n'
}

function TablePreview({ panel, csvBody, staffKey }: { panel: Panel; csvBody: Record<string, unknown> | null; staffKey: string }) {
  const [state, setState] = useState<{ busy: boolean; message: string }>({ busy: false, message: '' })

  async function download() {
    setState({ busy: true, message: '' })
    try {
      const blob = csvBody === null ? new Blob([tableToCsv(panel.table)], { type: 'text/csv' }) : await labDownload('/lab/csv', csvBody, staffKey)
      const url = URL.createObjectURL(blob)
      const link = document.createElement('a')
      link.href = url
      link.download = `opd-lab-${String(csvBody === null ? 'simulate' : (csvBody.tab ?? 'random'))}.csv`
      document.body.appendChild(link)
      link.click()
      link.remove()
      URL.revokeObjectURL(url)
      setState({ busy: false, message: 'CSV downloaded' })
    } catch (error) {
      setState({ busy: false, message: error instanceof Error ? error.message : 'The download failed' })
    }
  }

  const { columns, rows, truncated, total_rows: total } = panel.table
  const shown = rows.slice(0, PREVIEW_ROWS)
  return (
    <div className="hx-datatable">
      <div className="hx-datatable-bar">
        <p>
          Showing the first {shown.length} of {total} rows
          {truncated ? `; the table and the CSV are capped at ${rows.length} rows` : ''}.
        </p>
        <button type="button" className="hx-btn" onClick={download} disabled={state.busy}>
          {state.busy ? 'Preparing…' : 'Download CSV'}
        </button>
      </div>
      {state.message && <p role="status" className="hx-muted">{state.message}</p>}
      <div className="hx-table-wrap">
        <table className="hx-table hx-table-small">
          <caption>Every scored visit (predicted minus actual in the error column)</caption>
          <thead>
            <tr>
              {columns.map((column) => (
                <th key={column} scope="col">{column}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {shown.map((row, index) => (
              <tr key={index}>
                {row.map((cell, cellIndex) => (
                  <td key={cellIndex}>{cell === null ? '—' : String(cell)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

function Pending({ what }: { what: string }) {
  return (
    <p className="hx-muted" aria-label={`${what}: shown in the Monitoring tab`}>
      Shown in the Monitoring tab
    </p>
  )
}

function Body({ id, panel, csvBody, staffKey }: { id: string; panel: Panel; csvBody: Record<string, unknown> | null; staffKey: string }) {
  const { regression: r, classification: c, sure_unsure_wrong: s } = panel
  switch (id) {
    case 'regression':
      return (
        <>
          {r.note && <p className="hx-muted">{r.note}</p>}
          <Tiles>
            <Tile label="Visits scored" value={String(r.n)} />
            <Tile label="Average error (MAE)" value={`${num(r.mae)} min`} hint="Mean of |predicted − actual|, predicted = the headline estimate" />
            <Tile label="Median error" value={`${num(r.median_abs_error)} min`} hint="Median of |predicted − actual|" />
            <Tile label="RMSE" value={`${num(r.rmse)} min`} />
            <Tile label="R²" value={num(r.r2, 3)} />
            <Tile label="Bias" value={r.bias === null ? '—' : `${signed(r.bias)} min`} hint="Predicted minus actual. Negative means patients were told too short" />
            <Tile label="Within 5 min" value={pct(r.within_5)} />
            <Tile label="Within 10 min" value={pct(r.within_10)} />
            <Tile label="MAE of the median (p50)" value={`${num(r.mae_p50)} min`} hint="Error if the median alone were shown instead of the headline estimate" />
            {panel.coverage && <Tile label="80% range covered" value={pct(panel.coverage.coverage_80)} hint="Share of actual waits inside the shown range. About 80% is the target" />}
            {panel.coverage && <Tile label="Mean range width" value={`${num(panel.coverage.mean_width_min)} min`} />}
          </Tiles>
          <p className="hx-muted">Predicted is the headline estimate a patient sees. Bias is predicted minus actual: negative means told too short.</p>
        </>
      )
    case 'classification':
      return (
        <>
          <p className="hx-muted">
            Classes: {c.classes.map((name) => `${name} ${c.class_rules[name] ?? ''}`.trim()).join(' · ')}
          </p>
          <Tiles>
            <Tile label="Accuracy" value={pct(c.accuracy)} />
            <Tile label="Macro precision" value={pct(c.macro_precision)} />
            <Tile label="Macro recall" value={pct(c.macro_recall)} />
            <Tile label="Macro F1" value={pct(c.macro_f1)} />
          </Tiles>
          <DataTable
            caption="Confusion matrix: rows are the actual class, columns the predicted class"
            head={['Actual \\ Predicted', ...c.classes]}
            rows={c.confusion_matrix.map((row, index) => [c.classes[index], ...row])}
          />
          <DataTable
            caption="Per class"
            head={['Class', 'Precision', 'Recall', 'F1', 'Actual visits']}
            rows={c.per_class.map((row) => [row.class, pct(row.precision), pct(row.recall), pct(row.f1), row.support])}
          />
          <BinaryTable caption="Busy report" report={c.busy} />
          <BinaryTable caption="Quick report" report={c.quick} />
          <p className="hx-muted">{c.macro_note}</p>
        </>
      )
    case 'sure-unsure-wrong':
      return (
        <>
          <p className="hx-callout">{s.note}</p>
          <p className="hx-muted">
            Sure: {s.rules.sure}. Unsure: {s.rules.unsure}. Wrong: {s.rules.wrong}.
          </p>
          <BandTable caption="Overall" groups={[['All visits', s.overall]]} />
          <BandTable
            caption="By history of the wing"
            groups={[['Known wing', s.by_history_segment.known_wing], ['New wing', s.by_history_segment.new_wing]]}
          />
          <p className="hx-muted">{s.by_history_segment.rule}</p>
          <BandTable caption="By actual wait level" groups={Object.entries(s.by_actual_level)} />
          <BandTable caption="By strength of evidence" groups={Object.entries(s.by_evidence_strength)} />
          <p className="hx-muted">{s.evidence_note}</p>
        </>
      )
    case 'worst-misses':
      return (
        <DataTable
          caption="The ten predictions furthest from the real wait"
          head={['Record', 'Date', 'Wing', 'Department', 'Patients ahead', 'Actual', 'Predicted', 'Error']}
          rows={panel.worst_misses.map((m) => [m.record_id, m.date, m.wing, m.department, m.patients_ahead, num(m.actual), num(m.estimate), signed(m.error)])}
        />
      )
    case 'charts':
      return (
        <>
          <Charts panel={panel} />
          <TablePreview panel={panel} csvBody={csvBody} staffKey={staffKey} />
        </>
      )
    case 'latency':
      return panel.latency ? (
        <>
          <Tiles>
            <Tile label="Median (p50)" value={`${num(panel.latency.p50_ms)} ms`} />
            <Tile label="Slowest 5% (p95)" value={`${num(panel.latency.p95_ms)} ms`} />
            <Tile label="Rows per second" value={num(panel.latency.rows_per_s)} />
            <Tile label="Rows timed (n)" value={String(panel.latency.n)} />
            {panel.latency.challenger && <Tile label="Challenger median (p50)" value={`${num(panel.latency.challenger.p50_ms)} ms`} />}
            {panel.latency.challenger && <Tile label="Challenger slowest 5% (p95)" value={`${num(panel.latency.challenger.p95_ms)} ms`} />}
          </Tiles>
          {panel.latency.note && <p className="hx-muted">{panel.latency.note}</p>}
        </>
      ) : (
        <p className="hx-muted">Latency was not measured for this run</p>
      )
    case 'drift':
      return panel.drift ? <DriftView drift={panel.drift} /> : <Pending what="Drift and segments" />
    case 'champion':
      return panel.champion ? <ChampionView champion={panel.champion} /> : <Pending what="The champion / challenger comparison" />
    case 'run-ids':
      return panel.run ? (
        <>
          <Tiles>
            <Tile label="Run ID" value={panel.run.run_id} hint="First 12 hex characters of a hash of the settings, seed, model version and data" />
            <Tile label="Model version" value={panel.run.model_version} />
            <Tile label="Data hash" value={panel.run.data_hash} />
            <Tile label="Seed" value={panel.run.seed === null ? '—' : String(panel.run.seed)} />
          </Tiles>
          <DataTable caption="Settings of this run" head={['Setting', 'Value']} rows={Object.entries(panel.run.params).map(([key, value]) => [key, String(value)])} />
        </>
      ) : null
    default:
      return null
  }
}

export default function OutputsPanel({
  panel,
  csvBody = {},
  staffKey = '',
}: {
  panel: Panel | null
  csvBody?: Record<string, unknown> | null // null: the tab has no /lab/csv route, the CSV is made in the browser
  staffKey?: string
}) {
  return (
    <div className="hx-sections">
      {OUTPUT_SECTIONS.map((section) => (
        <Section key={section.id} id={section.id} label={section.label}>
          {panel && <Body id={section.id} panel={panel} csvBody={csvBody} staffKey={staffKey} />}
        </Section>
      ))}
    </div>
  )
}
