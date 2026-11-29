import type { ReactNode } from 'react'

// Small presentational pieces shared by the outputs panel, the monitoring views and the tabs.

export function Tile({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div className="hx-tile" title={hint}>
      <dt>{label}</dt>
      <dd>{value}</dd>
    </div>
  )
}

export function Tiles({ children }: { children: ReactNode }) {
  return <dl className="hx-tiles">{children}</dl>
}

export function DataTable({ caption, head, rows }: { caption: string; head: string[]; rows: ReactNode[][] }) {
  return (
    <div className="hx-table-wrap">
      <table className="hx-table">
        <caption>{caption}</caption>
        <thead>
          <tr>
            {head.map((cell, index) => (
              <th key={`${cell}-${index}`} scope="col">
                {cell}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, rowIndex) => (
            <tr key={rowIndex}>
              {row.map((cell, cellIndex) => (cellIndex === 0 ? <th key={cellIndex} scope="row">{cell}</th> : <td key={cellIndex}>{cell}</td>))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
