import { Calendar, CalendarClock, CircleDashed, Hash, ToggleLeft, Type } from 'lucide-react'
import type { ReactNode } from 'react'
import type { ColumnType, DatasetPreview as Preview, DataSource } from '../../types/api'
import { cn, formatCell, formatDateTime, formatNumber } from '../../utils/format'
import { Card, CardHeader } from '../ui/Card'
import { ConnectionStatusBadge } from '../ui/Feedback'

const TYPE_META: Record<ColumnType, { label: string; icon: ReactNode }> = {
  integer: { label: 'Whole number', icon: <Hash className="size-3.5" /> },
  decimal: { label: 'Decimal', icon: <Hash className="size-3.5" /> },
  boolean: { label: 'True / false', icon: <ToggleLeft className="size-3.5" /> },
  date: { label: 'Date', icon: <Calendar className="size-3.5" /> },
  datetime: { label: 'Date & time', icon: <CalendarClock className="size-3.5" /> },
  text: { label: 'Text', icon: <Type className="size-3.5" /> },
  empty: { label: 'Empty', icon: <CircleDashed className="size-3.5" /> },
}

export function ColumnTypeLabel({ type }: { type: ColumnType }) {
  const meta = TYPE_META[type]
  return (
    <span className="inline-flex items-center gap-1 text-xs text-muted">
      {meta.icon}
      {meta.label}
    </span>
  )
}

function SummaryItem({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="min-w-0">
      <dt className="text-xs font-medium tracking-label text-muted uppercase">{label}</dt>
      <dd className="mt-1 truncate text-sm font-semibold">{children}</dd>
    </div>
  )
}

/** "Connected Successfully" style facts about a data source. */
export function ConnectionSummary({ source }: { source: DataSource }) {
  return (
    <dl className="grid grid-cols-2 gap-x-6 gap-y-5 sm:grid-cols-3 lg:grid-cols-6">
      <SummaryItem label="Spreadsheet">{source.spreadsheet_name}</SummaryItem>
      <SummaryItem label="Sheet">{source.sheet_name}</SummaryItem>
      <SummaryItem label="Rows">{formatNumber(source.row_count)}</SummaryItem>
      <SummaryItem label="Columns">{formatNumber(source.column_count)}</SummaryItem>
      <SummaryItem label="Status">
        <ConnectionStatusBadge status={source.connection_status} />
      </SummaryItem>
      <SummaryItem label="Last import">{formatDateTime(source.last_sync_at)}</SummaryItem>
    </dl>
  )
}

export function DatasetPreview({ preview }: { preview: Preview }) {
  const { columns, rows } = preview
  return (
    <div className="space-y-6">
      <Card>
        <CardHeader
          title="Detected columns"
          description={`${formatNumber(preview.column_count)} columns · types are a first pass based on the values in each column`}
        />
        <ul className="grid divide-y divide-muted/15 sm:grid-cols-2 sm:divide-y-0 lg:grid-cols-3">
          {columns.map((column) => {
            const filled = column.non_empty_count + column.empty_count
            const pct = filled ? Math.round((column.non_empty_count / filled) * 100) : 0
            return (
              <li key={column.index} className="px-6 py-4 sm:border-b sm:border-muted/15">
                <div className="flex items-baseline justify-between gap-3">
                  <p className="truncate text-sm font-medium" title={column.name}>
                    {column.name}
                  </p>
                  <span className="shrink-0 font-mono text-xs text-muted tabular-nums">{pct}% filled</span>
                </div>
                <div className="mt-1 flex items-center justify-between gap-3">
                  <ColumnTypeLabel type={column.inferred_type} />
                  <span className="truncate text-xs text-muted" title={column.sample_values.map(formatCell).join(', ')}>
                    {column.sample_values.slice(0, 2).map(formatCell).join(', ')}
                  </span>
                </div>
              </li>
            )
          })}
        </ul>
      </Card>

      <Card className="overflow-hidden">
        <CardHeader
          title="First rows"
          description={`Showing ${formatNumber(rows.length)} of ${formatNumber(preview.row_count)} rows, exactly as stored`}
        />
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="bg-canvas/50 text-xs tracking-label text-muted uppercase">
              <tr>
                <th scope="col" className="w-14 px-4 py-3 font-medium">
                  Row
                </th>
                {columns.map((column) => (
                  <th key={column.index} scope="col" className="px-4 py-3 font-medium whitespace-nowrap">
                    {column.name}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-muted/15">
              {rows.map((row) => (
                <tr key={row.row_number} className="hover:bg-canvas/70">
                  <td className="px-4 py-2.5 text-xs text-muted tabular-nums">{row.row_number}</td>
                  {columns.map((column) => {
                    const value = row.values[column.index] ?? null
                    const numeric = column.inferred_type === 'integer' || column.inferred_type === 'decimal'
                    return (
                      <td
                        key={column.index}
                        className={cn(
                          'max-w-64 truncate px-4 py-2.5 whitespace-nowrap',
                          numeric && 'text-right tabular-nums',
                          value === null && 'text-muted',
                        )}
                      >
                        {value === null ? '—' : formatCell(value)}
                      </td>
                    )
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  )
}
