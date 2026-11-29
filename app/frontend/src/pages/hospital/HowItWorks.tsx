// "How it works": every statement comes from the project's own docs, config or code. Numbers are quoted only
// from docs/MODEL_CARD.md and carry a "Source:" line that names the file.

// A title or detail that is too wide for its box is given as lines (the first lines end with a space, so the text content
// of the element still reads as one sentence).
type Lines = string | string[]
const STEPS: { title: Lines; detail: Lines }[] = [
  { title: 'Data', detail: 'labelled visits' },
  { title: 'Validate', detail: 'ranges, categories' },
  { title: 'Clean', detail: 'unit slips, placeholders' },
  { title: 'Features', detail: 'known at arrival' },
  { title: 'Hybrid model', detail: ['linear baseline + ', 'quantile boosting'] },
  { title: 'Conformal range', detail: '+ online correction' },
  { title: 'API', detail: 'estimate, range, drivers' },
  { title: 'Logs and feedback', detail: 'real waits come back' },
  { title: 'Monitoring', detail: 'drift, live accuracy' },
  { title: ['Retrain / ', 'promotion gate'], detail: 'challenger must pass' },
]

const BOX_W = 160
const BOX_H = 88
const TITLE_LH = 17 // line height of a title line and of a detail line, in SVG units
const DETAIL_LH = 14
const NUM_ZONE = 22 // the step number sits at the top of the box; the text block is centred below it
const GAP = 34
const ROW_Y = [28, 196]
const x = (column: number) => 20 + column * (BOX_W + GAP)

/** Position of step i: the first five run left to right, the next five right to left, so the loop closes at the left. */
function place(index: number): { x: number; y: number } {
  return index < 5 ? { x: x(index), y: ROW_Y[0] } : { x: x(9 - index), y: ROW_Y[1] }
}

const asLines = (text: Lines) => (Array.isArray(text) ? text : [text])
const joined = (text: Lines) => asLines(text).join('')

/** The title and the detail of a step as two <text> elements, the block of lines centred in the box below the step number. */
function StepText({ step, cx, top }: { step: { title: Lines; detail: Lines }; cx: number; top: number }) {
  const title = asLines(step.title)
  const detail = asLines(step.detail)
  const block = title.length * TITLE_LH + 6 + detail.length * DETAIL_LH
  const start = top + NUM_ZONE + (BOX_H - NUM_ZONE - 4 - block) / 2
  const titleY = start + 13
  const detailY = start + title.length * TITLE_LH + 6 + 11
  const spans = (lines: string[], y: number, lineHeight: number) =>
    lines.map((line, i) => (
      <tspan key={line} x={cx} y={y + i * lineHeight}>
        {line}
      </tspan>
    ))
  return (
    <>
      <text textAnchor="middle" className="hx-flow-title">{spans(title, titleY, TITLE_LH)}</text>
      <text textAnchor="middle" className="hx-flow-detail">{spans(detail, detailY, DETAIL_LH)}</text>
    </>
  )
}

function FlowDiagram() {
  const width = x(4) + BOX_W + 20
  return (
    <svg className="hx-flow" viewBox={`0 0 ${width} ${ROW_Y[1] + BOX_H + 40}`} role="img" aria-labelledby="flow-title" aria-describedby="flow-desc">
      <title id="flow-title">Data flow of OPD Pulse, from data to retraining</title>
      <desc id="flow-desc">
        Ten steps in order: data, validate, clean, features, hybrid model (linear baseline plus quantile boosting), conformal range plus
        online correction, API, logs and feedback, monitoring, and the retrain / promotion gate. A dashed arrow leads from the retrain /
        promotion gate back to the data: a retrained model is trained on the labelled data again.
      </desc>
      <defs>
        <marker id="flow-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M0 0L10 5L0 10z" className="hx-flow-head" />
        </marker>
      </defs>
      {STEPS.map((step, index) => {
        const p = place(index)
        return (
          <g key={joined(step.title)}>
            <rect x={p.x} y={p.y} width={BOX_W} height={BOX_H} rx="10" className={index === 4 || index === 5 ? 'hx-flow-box hx-flow-core' : 'hx-flow-box'} />
            <text x={p.x + BOX_W / 2} y={p.y + 17} textAnchor="middle" className="hx-flow-num">{index + 1}</text>
            <StepText step={step} cx={p.x + BOX_W / 2} top={p.y} />
          </g>
        )
      })}
      {STEPS.slice(0, -1).map((step, index) => {
        const a = place(index)
        const b = place(index + 1)
        const horizontal = a.y === b.y
        const d = horizontal
          ? a.x < b.x
            ? `M${a.x + BOX_W} ${a.y + BOX_H / 2} H${b.x - 2}`
            : `M${a.x} ${a.y + BOX_H / 2} H${b.x + BOX_W + 2}`
          : `M${a.x + BOX_W / 2} ${a.y + BOX_H} V${b.y - 2}`
        return <path key={joined(step.title)} d={d} className="hx-flow-line" markerEnd="url(#flow-arrow)" />
      })}
      <path d={`M${x(0) + BOX_W / 2} ${ROW_Y[1]} V${ROW_Y[0] + BOX_H + 2}`} className="hx-flow-line hx-flow-loop" markerEnd="url(#flow-arrow)" />
      <text x={x(0) + BOX_W / 2 + 10} y={(ROW_Y[0] + BOX_H + ROW_Y[1]) / 2 + 4} className="hx-flow-note">retrain on labelled data</text>
    </svg>
  )
}

const Source = ({ children }: { children: string }) => <p className="hx-source-line">Source: {children}</p>

export default function HowItWorks() {
  return (
    <div className="hx-tabbody hx-how">
      <p className="hx-banner hx-banner-synthetic">
        Everything on this page is taken from the project&apos;s own documents and code. The data behind it is synthetic: nothing here is a statement about a
        real hospital.
      </p>

      <section className="hx-section" aria-labelledby="how-flow">
        <h2 id="how-flow">Data flow</h2>
        <FlowDiagram />
        <p className="hx-muted">
          The first four steps run the same way for training data and for every request, so what the model learns from is cleaned by the same rules as what
          it is asked about. A promoted model is a new model folder; shipping it needs an image rebuild.
        </p>
        <Source>README.md (How it works); docs/DATASHEET.md section 4.</Source>
      </section>

      <section className="hx-section" aria-labelledby="how-model">
        <h2 id="how-model">What the model is</h2>
        <p>
          It is a <strong>trained model, not a rule</strong>. It learned its behaviour from labelled visits; nobody typed in a formula such as &quot;wait = queue × consult time&quot;.
          It has five parts:
        </p>
        <ol>
          <li>A sign-guarded linear baseline (queue length, doctors on duty, consultation time and similar inputs). It keeps growing beyond the queue sizes seen in training.</li>
          <li>Three gradient-boosted quantile models (p10, p50, p90) fitted on what the baseline gets wrong.</li>
          <li>A conformal range built from calibration residuals and shown as an 80% range.</li>
          <li>A per-wing online correction learned from the real waits staff report back (capped at plus or minus 60 minutes).</li>
          <li>An adaptive step that widens or narrows the range when recent outcomes fall outside it.</li>
        </ol>
        <p>
          The headline estimate is the median moved a quarter of the way towards the p90, so it leans towards the longer wait. A simpler Gamma model answers if the
          main model fails.
        </p>
        <h3>Its limits, in the project&apos;s own measurements</h3>
        <ul>
          <li>The 80% range is the part that works. On the final month (August) it covered 79.9% [74.5%, 86.0%] with a mean width of 25.57 minutes.</li>
          <li>
            The point estimate is not shown to beat the old gradient-boosting model: on that month its error was 7.67 minutes [6.93, 8.42] against 7.03 [6.19, 7.82], not
            detectably different.
          </li>
          <li>August had already influenced earlier decisions, so there is no independent real test.</li>
        </ul>
        <Source>docs/MODEL_CARD.md sections 1, 5A and 9; README.md.</Source>
      </section>

      <section className="hx-section" aria-labelledby="how-prediction">
        <h2 id="how-prediction">How one prediction is made</h2>
        <p>The model gets eight inputs, all known when the patient asks (a visit date is optional). A worked example of a request:</p>
        <table className="hx-table">
          <caption>The eight inputs of one example request (an illustration, not a result)</caption>
          <thead>
            <tr>
              <th scope="col">Input</th>
              <th scope="col">Example</th>
              <th scope="col">Meaning</th>
            </tr>
          </thead>
          <tbody>
            {[
              ['patients_ahead', '40', 'people waiting ahead of the patient'],
              ['doctors_on_duty', '4', 'doctors on shift'],
              ['arrival_hour', '10', 'hour of arrival (0 to 23)'],
              ['avg_consult_min', '12.0', 'typical consultation length, minutes'],
              ['lab_tests_pending', '8', 'laboratory backlog'],
              ['distance_km', '12.4', "the patient's distance, kilometres"],
              ['department', 'General', 'General, Orthopaedics or Paediatrics'],
              ['wing', 'Old Wing', 'Old Wing, New Wing or Annexe'],
            ].map(([name, example, meaning]) => (
              <tr key={name}>
                <th scope="row">{name}</th>
                <td>{example}</td>
                <td>{meaning}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <ol>
          <li>The request is checked and cleaned with the same rules as the training data.</li>
          <li>Features are built from these inputs only; the record id and the wait itself are never inputs.</li>
          <li>The linear baseline gives a first estimate from the queue, the doctors and the consultation time.</li>
          <li>The boosted models correct it and give a low (p10), middle (p50) and high (p90) wait.</li>
          <li>The conformal step widens that into an 80% range, and the per-wing correction shifts it by what recent real waits taught.</li>
          <li>The headline estimate is the median moved a quarter of the way to the high end; the explanation splits it into minutes per input group.</li>
        </ol>
        <p className="hx-muted">No number is shown for this example on purpose: use the User interface to see a real estimate for your own inputs.</p>
        <Source>docs/MODEL_CARD.md section 1; docs/DATASHEET.md section 2; README.md (How it works).</Source>
      </section>

      <section className="hx-section" aria-labelledby="how-unseen">
        <h2 id="how-unseen">Seen and unseen situations</h2>
        <p>
          The model is reliable where it has seen similar visits and weaker where it has not. The labelled history is two regimes: the queue averaged 38.564 patients in
          January to June and 75.08 in July and August, and the mean wait moved from 72.8 to 111.23 minutes.
        </p>
        <ul>
          <li>An input outside the range seen in training produces a warning in the response. The linear baseline keeps growing beyond the queues seen in training; the project does not claim it does so correctly.</li>
          <li>
            In the first surge month the earlier v2 range covered only 63.1% of waits [55.4%, 70.3%], well under the 80% target. New Wing had 57.1% coverage in the final month, on
            only 28 visits, which the model card labels insufficient evidence.
          </li>
          <li>
            In the Random and Simulate tabs, a wing marked <em>new</em> is one with fewer than 30 known outcomes before the visit. It is judged separately because the model has little to learn from there.
          </li>
        </ul>
        <Source>docs/MODEL_CARD.md sections 3, 5D, 7 and 10; config/lab.yaml (history.known_min_outcomes).</Source>
      </section>

      <section className="hx-section" aria-labelledby="how-cannot">
        <h2 id="how-cannot">What the model cannot do</h2>
        <ul>
          <li>It cannot be used for triage, for deciding anyone&apos;s care, or for judging real staff.</li>
          <li>It makes no fairness claim: the data has no attributes about people, so none could be checked.</li>
          <li>It does not see the future. For a day that has not happened the queue is unknown, so a forecast uses the typical queue and goes flat; it cannot see a surge or a new wing coming.</li>
          <li>The online correction is learned per wing, so a shock that hits one department in every wing is not corrected.</li>
          <li>A new wing has no history of its own, so its errors cannot be judged well; the lab treats a wing with fewer than 30 known outcomes as new and reports it as its own segment.</li>
          <li>The estimate is advisory. It is not a promise to the patient.</li>
        </ul>
        <Source>docs/MODEL_CARD.md sections 2, 3, 8 and 10; the Simulate tab&apos;s own note.</Source>
      </section>

      <section className="hx-section" aria-labelledby="how-retrain">
        <h2 id="how-retrain">How monitoring triggers a retrain</h2>
        <ol>
          <li>
            <strong>Drift tests</strong> compare recent requests with a reference period: a two-sample Kolmogorov-Smirnov test, or a normalised Wasserstein distance when the
            reference is large, for numbers and a chi-squared test for wing and department. P-values are adjusted together (Holm). The population stability index (PSI) is a second number
            with bands at 0.10 and 0.25; it is convention, not a test.
          </li>
          <li>
            <strong>Live accuracy</strong> comes from the real waits staff enter afterwards: coverage of the 80% range, error and how often patients were told too short.
          </li>
          <li>
            <strong>The retrain policy</strong> asks for a retrain when at least 1 feature is flagged by the drift tests, or when live coverage is below 70% over at least 30 outcomes. A scheduled job
            evaluates it; it never retrains by itself.
          </li>
          <li>
            <strong>The promotion gate</strong> decides whether a retrained challenger replaces the champion. It must beat the champion&apos;s MAE by at least 5%, make no wing or department
            more than 5% worse, keep coverage of the 80% range between 70% and 90%, grow the share of patients told 15+ minutes too short by at most 2 percentage points, and pass a day-block
            bootstrap on the MAE difference. Otherwise the champion is kept.
          </li>
        </ol>
        <p>The Monitoring tab runs exactly these functions on the data you choose and writes the verdict from the numbers.</p>
        <Source>config/data.yaml (monitoring, retraining, gates); src/opd/monitoring/drift.py and retrain_policy.py; src/opd/evaluation/gates.py.</Source>
      </section>

      <section className="hx-section" aria-labelledby="how-data">
        <h2 id="how-data">Where synthetic and real data are used</h2>
        <table className="hx-table">
          <caption>Which data each part of this interface uses</caption>
          <thead>
            <tr>
              <th scope="col">Part</th>
              <th scope="col">Data</th>
              <th scope="col">What it shows</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">Real data tab</th>
              <td>The project&apos;s labelled history (1,300 rows, January to August)</td>
              <td>An out-of-time backtest: each month predicted from earlier months only</td>
            </tr>
            <tr>
              <th scope="row">Random data tab</th>
              <td>Rows generated from your 8 settings</td>
              <td>How the model behaves under those settings; labelled synthetic</td>
            </tr>
            <tr>
              <th scope="row">Simulate my hospital tab</th>
              <td>A generated hospital and its forecast days</td>
              <td>A flat forecast against the simulated truth; labelled synthetic</td>
            </tr>
            <tr>
              <th scope="row">Monitoring tab</th>
              <td>The backtest, or generated rows scored by both models</td>
              <td>Drift, segments, champion against challenger; the reference rows are the early months of the labelled history</td>
            </tr>
          </tbody>
        </table>
        <p>
          The datasheet is explicit that the labelled history is itself <strong>synthetic</strong>: no real patient, hospital or clinician is behind any row. So the Real data tab is
          &quot;real&quot; only in the sense that it is the project&apos;s own labelled history and is never mixed with the generated rows. Real and generated rows are never combined in one result.
        </p>
        <p>
          Real public data (the US NHAMCS emergency-department files) was used only in the separate V4 final evaluation, not in this interface.
        </p>
        <Source>docs/DATASHEET.md (the top note, sections 2 and 8, and the V4 update); config/lab.yaml (labels).</Source>
      </section>
    </div>
  )
}
