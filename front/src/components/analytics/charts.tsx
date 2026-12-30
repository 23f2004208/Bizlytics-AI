/**
 * Recharts 3 charts for the dashboard (verified against recharts 3.10.1 types).
 *
 * Design rules (dataviz method): one series per chart, so a single validated hue
 * (--chart-series) and no legend box — the card title names the series; 2px lines,
 * bars <= 24px with 4px rounded data-ends; solid hairline grid; text in ink tokens,
 * never the series colour; a tooltip on every chart and a table view twin.
 */
import type { ReactNode } from 'react'
import type { TooltipContentProps } from 'recharts'
import { Area, AreaChart, Bar, BarChart, CartesianGrid, LabelList, Tooltip, XAxis, YAxis } from 'recharts'
import type { BreakdownItem, Distribution, SalesTrend, TrendPoint } from '../../types/api'
import { formatMoney, formatNumber, formatPercent, formatPeriod } from '../../utils/format'
import { DataTable } from '../ui/Layout'

const tick = { fill: 'var(--chart-label)', fontSize: 12 }
const AXIS_NAME_LIMIT = 20

function TooltipBox({ title, children }: { title: ReactNode; children: ReactNode }) {
  return (
    <div
      role="status"
      aria-live="polite"
      className="glass-dense min-w-40 rounded-lg border px-3 py-2 text-xs"
    >
      <p className="mb-1 text-muted">{title}</p>
      {children}
    </div>
  )
}

function TooltipRow({ label, value, keyed }: { label: string; value: string; keyed?: boolean }) {
  return (
    <p className="flex items-center justify-between gap-4">
      <span className="flex items-center gap-1.5 text-muted">
        {/* Line key, not a box: identity sits beside the text, never in it. */}
        {keyed && <span aria-hidden className="h-0.5 w-3 rounded-full bg-(--chart-series)" />}
        {label}
      </span>
      <span className="font-mono font-semibold text-ink tabular-nums">{value}</span>
    </p>
  )
}

// --- Sales trend ----------------------------------------------------------------

interface TrendProps {
  trend: SalesTrend
  view: 'chart' | 'table'
}

export function SalesTrendChart({ trend, view }: TrendProps) {
  const { currency, granularity, points } = trend
  if (view === 'table') {
    return (
      <div className="max-h-80 overflow-y-auto">
        <DataTable<TrendPoint>
          caption="Revenue by period"
          rows={points}
          rowKey={(row) => row.period}
          columns={[
            { key: 'period', header: 'Period', render: (row) => formatPeriod(row.period, granularity) },
            { key: 'revenue', header: 'Revenue', align: 'right', render: (row) => formatMoney(row.revenue, currency) },
            ...(trend.has_transactions
              ? [{ key: 'tx', header: 'Transactions', align: 'right' as const, render: (row: TrendPoint) => formatNumber(row.transactions) }]
              : [{ key: 'rec', header: 'Sales records', align: 'right' as const, render: (row: TrendPoint) => formatNumber(row.records) }]),
            ...(trend.has_quantity
              ? [{ key: 'qty', header: 'Units', align: 'right' as const, render: (row: TrendPoint) => formatNumber(row.quantity) }]
              : []),
          ]}
        />
      </div>
    )
  }

  const renderTooltip = ({ active, payload }: TooltipContentProps) => {
    const point = active ? (payload?.[0]?.payload as TrendPoint | undefined) : undefined
    if (!point) return null
    return (
      <TooltipBox title={formatPeriod(point.period, granularity)}>
        <TooltipRow keyed label="Revenue" value={formatMoney(point.revenue, currency)} />
        {trend.has_transactions ? (
          <TooltipRow label="Transactions" value={formatNumber(point.transactions)} />
        ) : (
          <TooltipRow label="Sales records" value={formatNumber(point.records)} />
        )}
        {trend.has_quantity && <TooltipRow label="Units" value={formatNumber(point.quantity)} />}
      </TooltipBox>
    )
  }

  return (
    <AreaChart
      responsive
      width="100%"
      height={280}
      data={points}
      margin={{ top: 8, right: 8, bottom: 0, left: 0 }}
      title="Revenue over time"
      desc={`${granularity === 'day' ? 'Daily' : granularity === 'week' ? 'Weekly' : 'Monthly'} revenue, ${points.length} periods`}
    >
      <CartesianGrid stroke="var(--chart-grid)" vertical={false} />
      <XAxis
        dataKey="period"
        tickFormatter={(value) => formatPeriod(String(value), granularity, 'axis')}
        tick={tick}
        stroke="var(--chart-axis)"
        tickLine={false}
        minTickGap={28}
        interval="preserveStartEnd"
      />
      <YAxis
        tickFormatter={(value) => formatMoney(Number(value), currency, true)}
        tick={tick}
        axisLine={false}
        tickLine={false}
        width="auto"
      />
      <Tooltip cursor={{ stroke: 'var(--chart-cursor)', strokeWidth: 1 }} content={renderTooltip} />
      <Area
        type="linear"
        dataKey="revenue"
        name="Revenue"
        stroke="var(--chart-series)"
        strokeWidth={2}
        fill="var(--chart-series-wash)"
        fillOpacity={1}
        dot={false}
        activeDot={{ r: 4, fill: 'var(--chart-series)', stroke: 'var(--chart-surface)', strokeWidth: 2 }}
      />
    </AreaChart>
  )
}

// --- Horizontal bars (products, categories, locations, customers) ---------------------

interface BarsProps {
  items: BreakdownItem[]
  currency: string | null
  view: 'chart' | 'table'
  entity: string
  showQuantity?: boolean
}

function shorten(name: string): string {
  return name.length > AXIS_NAME_LIMIT ? `${name.slice(0, AXIS_NAME_LIMIT - 1)}…` : name
}

export function BreakdownBars({ items, currency, view, entity, showQuantity }: BarsProps) {
  if (view === 'table') {
    return (
      <DataTable<BreakdownItem>
        caption={`Revenue by ${entity}`}
        rows={items}
        rowKey={(row) => row.name}
        columns={[
          { key: 'name', header: entity[0].toUpperCase() + entity.slice(1), render: (row) => row.name },
          { key: 'revenue', header: 'Revenue', align: 'right', render: (row) => formatMoney(row.revenue, currency) },
          { key: 'share', header: 'Share', align: 'right', render: (row) => formatPercent(row.share) },
          ...(showQuantity
            ? [{ key: 'qty', header: 'Units', align: 'right' as const, render: (row: BreakdownItem) => formatNumber(row.quantity) }]
            : []),
          { key: 'records', header: 'Sales records', align: 'right', render: (row) => formatNumber(row.records) },
        ]}
      />
    )
  }

  const renderTooltip = ({ active, payload }: TooltipContentProps) => {
    const item = active ? (payload?.[0]?.payload as BreakdownItem | undefined) : undefined
    if (!item) return null
    return (
      <TooltipBox title={item.name}>
        <TooltipRow keyed label="Revenue" value={formatMoney(item.revenue, currency)} />
        <TooltipRow label="Share of revenue" value={formatPercent(item.share)} />
        {showQuantity && <TooltipRow label="Units" value={formatNumber(item.quantity)} />}
      </TooltipBox>
    )
  }

  // 24px bands per bar: 18px bar + 6px air (bars stay <= 24px thick).
  const height = Math.max(120, items.length * 32 + 16)
  return (
    <BarChart
      responsive
      layout="vertical"
      width="100%"
      height={height}
      data={items}
      margin={{ top: 0, right: 64, bottom: 0, left: 0 }}
      title={`Revenue by ${entity}`}
      desc={`Top ${items.length} ${entity} values by revenue`}
    >
      <XAxis type="number" hide />
      <YAxis
        type="category"
        dataKey="name"
        tick={tick}
        tickFormatter={(value) => shorten(String(value))}
        axisLine={false}
        tickLine={false}
        width={150}
      />
      <Tooltip cursor={{ fill: 'var(--chart-grid)' }} content={renderTooltip} />
      <Bar dataKey="revenue" name="Revenue" fill="var(--chart-series)" barSize={18} radius={[0, 4, 4, 0]}>
        <LabelList
          dataKey="revenue"
          position="right"
          fill="var(--chart-label)"
          fontSize={12}
          formatter={(value) => formatMoney(Number(value), currency, true)}
        />
      </Bar>
    </BarChart>
  )
}

// --- Distribution ----------------------------------------------------------------------

interface DistributionProps {
  distribution: Distribution
  view: 'chart' | 'table'
}

export function DistributionChart({ distribution, view }: DistributionProps) {
  const { currency, bins, basis } = distribution
  const unit = basis === 'transaction' ? 'Transactions' : 'Sales records'
  const data = bins.map((bin) => ({
    ...bin,
    label: `${formatMoney(bin.start, currency, true)}–${formatMoney(bin.end, currency, true)}`,
  }))

  if (view === 'table') {
    return (
      <DataTable
        caption="Distribution of sale values"
        rows={data}
        rowKey={(row) => row.start}
        columns={[
          { key: 'range', header: 'Value range', render: (row) => row.label },
          { key: 'count', header: unit, align: 'right', render: (row) => formatNumber(row.count) },
        ]}
      />
    )
  }

  const renderTooltip = ({ active, payload }: TooltipContentProps) => {
    const bin = active ? (payload?.[0]?.payload as (typeof data)[number] | undefined) : undefined
    if (!bin) return null
    return (
      <TooltipBox title={bin.label}>
        <TooltipRow keyed label={unit} value={formatNumber(bin.count)} />
      </TooltipBox>
    )
  }

  return (
    <BarChart
      responsive
      width="100%"
      height={220}
      data={data}
      margin={{ top: 8, right: 8, bottom: 0, left: 0 }}
      title="Distribution of sale values"
      desc={`${formatNumber(distribution.count)} ${unit.toLowerCase()} grouped into ${bins.length} value ranges`}
    >
      <CartesianGrid stroke="var(--chart-grid)" vertical={false} />
      <XAxis
        dataKey="start"
        tickFormatter={(value) => formatMoney(Number(value), currency, true)}
        tick={tick}
        stroke="var(--chart-axis)"
        tickLine={false}
        minTickGap={16}
      />
      <YAxis tick={tick} axisLine={false} tickLine={false} allowDecimals={false} width="auto" />
      <Tooltip cursor={{ fill: 'var(--chart-grid)' }} content={renderTooltip} />
      <Bar dataKey="count" name={unit} fill="var(--chart-series)" maxBarSize={24} radius={[4, 4, 0, 0]} />
    </BarChart>
  )
}
