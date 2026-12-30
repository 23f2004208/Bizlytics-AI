/**
 * The dashboard as a downloadable PDF, drawn from the data already on the page.
 *
 * Pages are drawn on a canvas with the app's own fonts (always in light colours), so currency
 * symbols such as "₹" and names in any script come out right.
 */
import type { Breakdown, DashboardSummary, Distribution, Metric, SalesTrend } from '../types/api'
import { formatDateTime, formatDay, formatMoney, formatNumber, formatPercent, formatPeriod, formatSignedPercent } from './format'
import { buildPdf, PAGE_HEIGHT, PAGE_WIDTH, type PageImage } from './pdf'

export interface ReportBreakdown {
  title: string
  entity: string
  /** Null when the section could not be loaded. */
  data: Breakdown | null
  showQuantity?: boolean
}

export interface DashboardReport {
  businessName: string
  summary: DashboardSummary
  /** Null when it could not be loaded; otherwise at the granularity shown on the page. */
  trend: SalesTrend | null
  trendUnavailableReason?: string | null
  breakdowns: ReportBreakdown[]
  distribution: Distribution | null
}

const SCALE = 2.5
const MARGIN = 44
const WIDTH = PAGE_WIDTH - MARGIN * 2
const BOTTOM = PAGE_HEIGHT - 52
const FONT = "'Geist Variable', 'Inter Variable', system-ui, sans-serif"
const INK = '#1b2433'
const MUTED = '#4c5869'
const LINE = '#dde3ec'
const SERIES = '#24324a'
const ACCENT = '#c0843a'
const LOAD_FAILED = 'This section could not be loaded when the report was created.'

interface TextStyle {
  size?: number
  weight?: number
  color?: string
  align?: CanvasTextAlign
}

interface Column {
  header: string
  width: number
  right?: boolean
}

class ReportCanvas {
  readonly pages: HTMLCanvasElement[] = []
  ctx!: CanvasRenderingContext2D
  y = MARGIN

  constructor() {
    this.addPage()
  }

  addPage() {
    const canvas = document.createElement('canvas')
    canvas.width = Math.round(PAGE_WIDTH * SCALE)
    canvas.height = Math.round(PAGE_HEIGHT * SCALE)
    const ctx = canvas.getContext('2d')
    if (!ctx) throw new Error('Canvas is not available')
    ctx.scale(SCALE, SCALE)
    ctx.fillStyle = '#ffffff'
    ctx.fillRect(0, 0, PAGE_WIDTH, PAGE_HEIGHT)
    this.pages.push(canvas)
    this.ctx = ctx
    this.y = MARGIN
  }

  /** Start a new page unless `height` still fits on this one. */
  ensure(height: number) {
    if (this.y + height > BOTTOM) this.addPage()
  }

  style({ size = 10, weight = 400, color = INK, align = 'left' }: TextStyle = {}) {
    this.ctx.font = `${weight} ${size}px ${FONT}`
    this.ctx.fillStyle = color
    this.ctx.textAlign = align
    this.ctx.textBaseline = 'alphabetic'
  }

  /** One line of text, shortened with "…" when wider than `max`. */
  text(value: string, x: number, y: number, style: TextStyle = {}, max = WIDTH) {
    this.style(style)
    let shown = value
    if (this.ctx.measureText(shown).width > max) {
      const chars = Array.from(value)
      while (chars.length > 1 && this.ctx.measureText(`${chars.join('')}…`).width > max) chars.pop()
      shown = `${chars.join('').trimEnd()}…`
    }
    this.ctx.fillText(shown, x, y)
  }

  wrap(value: string, style: TextStyle, max: number): string[] {
    this.style(style)
    const lines: string[] = []
    let line = ''
    for (const word of value.split(/\s+/)) {
      const next = line ? `${line} ${word}` : word
      if (line && this.ctx.measureText(next).width > max) {
        lines.push(line)
        line = word
      } else line = next
    }
    if (line) lines.push(line)
    return lines
  }

  /** Wrapped text at the cursor; moves the cursor below it. */
  paragraph(value: string, style: TextStyle = {}) {
    const lineHeight = (style.size ?? 10) * 1.45
    for (const text of this.wrap(value, style, WIDTH)) {
      this.ensure(lineHeight)
      this.y += lineHeight
      this.text(text, MARGIN, this.y - lineHeight * 0.3, style)
    }
  }

  rule(y: number, x1 = MARGIN, x2 = MARGIN + WIDTH) {
    this.ctx.fillStyle = LINE
    this.ctx.fillRect(x1, y, x2 - x1, 0.75)
  }

  /** Section title, kept on the same page as the first `keepWith` points below it. */
  heading(title: string, subtitle: string | undefined, keepWith: number) {
    this.ensure(48 + keepWith)
    this.y += 30
    this.text(title, MARGIN, this.y, { size: 14, weight: 600 })
    if (subtitle) {
      this.y += 14
      this.text(subtitle, MARGIN, this.y, { size: 9, color: MUTED })
    }
    this.y += 10
  }

  table(columns: Column[], rows: string[][]) {
    const drawRow = (cells: string[], style: TextStyle) => {
      let x = MARGIN
      cells.forEach((cell, i) => {
        const { width, right } = columns[i]
        this.text(cell, right ? x + width - 4 : x + 4, this.y + 12, { ...style, align: right ? 'right' : 'left' }, width - 8)
        x += width
      })
      this.y += 18
      this.rule(this.y)
    }
    const header = () => drawRow(columns.map((column) => column.header), { size: 8.5, weight: 600, color: MUTED })
    this.ensure(36)
    header()
    for (const row of rows) {
      if (this.y + 18 > BOTTOM) {
        this.addPage()
        header()
      }
      drawRow(row, { size: 9 })
    }
  }
}

function metricCell(metric: Metric, format: (value: number | null) => string): { value: string; note?: string } {
  return metric.available ? { value: format(metric.value) } : { value: 'Not available', note: metric.reason ?? undefined }
}

function drawSummary(page: ReportCanvas, { metrics, currency, quality, date_range }: DashboardSummary) {
  const growth = metrics.revenue_growth
  const average = metrics.average_transaction_value
  const money = (value: number | null) => formatMoney(value, currency)
  const tiles: { label: string; value: string; note?: string }[] = [
    {
      label: 'Total revenue',
      value: money(metrics.total_revenue.value),
      note:
        growth.available && growth.value !== null
          ? `${formatSignedPercent(growth.value)} vs previous ${growth.window_days} days`
          : (growth.reason ?? undefined),
    },
    metrics.total_transactions.available
      ? { label: 'Transactions', value: formatNumber(metrics.total_transactions.value) }
      : { label: 'Sales records', value: formatNumber(metrics.sales_records.value), note: 'Transaction ID not detected' },
    !average.available && average.fallback
      ? { label: average.fallback.label, value: money(average.fallback.value) }
      : { label: 'Average transaction value', ...metricCell(average, money) },
    { label: 'Units sold', ...metricCell(metrics.total_quantity, formatNumber) },
    { label: 'Customers', ...metricCell(metrics.customer_count, formatNumber) },
    {
      label: 'Valid records',
      value: formatNumber(quality.rows_accepted),
      note: `${quality.health_score}% healthy · ${formatNumber(quality.rows_rejected)} set aside · ${date_range.days_with_sales} days with sales`,
    },
  ]

  page.heading('Key figures', undefined, 160)
  const gap = 10
  const width = (WIDTH - gap * 2) / 3
  const height = 74
  tiles.forEach((tile, i) => {
    const x = MARGIN + (i % 3) * (width + gap)
    const y = page.y + Math.floor(i / 3) * (height + gap)
    page.ctx.fillStyle = '#f4f6fa'
    page.ctx.fillRect(x, y, width, height)
    page.text(tile.label, x + 10, y + 17, { size: 8.5, color: MUTED }, width - 20)
    page.text(tile.value, x + 10, y + 37, { size: 15, weight: 600 }, width - 20)
    if (tile.note) {
      const style = { size: 7.5, color: MUTED }
      const [first, ...rest] = page.wrap(tile.note, style, width - 20)
      page.text(first, x + 10, y + 53, style, width - 20)
      if (rest.length > 0) page.text(rest.join(' '), x + 10, y + 64, style, width - 20)
    }
  })
  page.y += height * 2 + gap
}

/**
 * Axis with gridlines at round values (always including zero) that cover `min` to `max`.
 * Returns the plot area and the value-to-y mapping.
 */
function drawAxes(page: ReportCanvas, height: number, min: number, max: number, label: (value: number) => string, minStep = 0) {
  const rough = (Math.max(0, max) - Math.min(0, min)) / 4 || 1
  const power = 10 ** Math.floor(Math.log10(rough))
  const step = Math.max(minStep, ([1, 2, 5].find((n) => n * power >= rough) ?? 10) * power)
  const first = Math.floor(Math.min(0, min) / step)
  const last = Math.max(first + 1, Math.ceil(Math.max(0, max) / step))
  const low = first * step
  const range = (last - first) * step
  const left = MARGIN + 52
  const right = MARGIN + WIDTH
  const top = page.y + 8
  const toY = (value: number) => top + height - ((value - low) / range) * height
  for (let i = first; i <= last; i += 1) {
    const value = i * step
    page.rule(toY(value), left, right)
    page.text(label(value), left - 6, toY(value) + 3, { size: 8, color: MUTED, align: 'right' }, 48)
  }
  return { left, right, bottom: top + height, toY }
}

function drawTrend(page: ReportCanvas, trend: SalesTrend | null, unavailableReason?: string | null) {
  if (unavailableReason || !trend || trend.points.length === 0) {
    page.heading('Sales trend', undefined, 20)
    page.paragraph(unavailableReason || (trend ? 'No sales in this period.' : LOAD_FAILED), { color: MUTED })
    return
  }
  const { points, currency, granularity } = trend
  const height = 130
  page.heading('Sales trend', `Revenue per ${granularity} · ${points.length} periods`, height + 60)
  const values = points.map((point) => point.revenue)
  const axes = drawAxes(page, height, Math.min(...values), Math.max(...values), (v) => formatMoney(v, currency, true))
  const span = axes.right - axes.left
  const toX = (i: number) => axes.left + (points.length === 1 ? span / 2 : (span * i) / (points.length - 1))

  const { ctx } = page
  ctx.beginPath()
  points.forEach((point, i) => ctx.lineTo(toX(i), axes.toY(point.revenue)))
  ctx.strokeStyle = SERIES
  ctx.lineWidth = 1.5
  ctx.lineJoin = 'round'
  ctx.stroke()
  if (points.length === 1) {
    ctx.fillStyle = SERIES
    ctx.fillRect(toX(0) - 2, axes.toY(points[0].revenue) - 2, 4, 4)
  }

  const labels = Math.min(6, points.length)
  for (let n = 0; n < labels; n += 1) {
    const i = labels === 1 ? 0 : Math.round((n * (points.length - 1)) / (labels - 1))
    const align = labels === 1 ? 'center' : n === 0 ? 'left' : n === labels - 1 ? 'right' : 'center'
    page.text(formatPeriod(points[i].period, granularity, 'axis'), toX(i), axes.bottom + 13, { size: 8, color: MUTED, align })
  }
  page.y = axes.bottom + 22

  const best = points.reduce((a, b) => (b.revenue > a.revenue ? b : a))
  page.paragraph(`Highest: ${formatPeriod(best.period, granularity)} with ${formatMoney(best.revenue, currency)}.`, { size: 9, color: MUTED })
}

function drawBreakdown(page: ReportCanvas, { title, entity, data, showQuantity }: ReportBreakdown) {
  if (!data || !data.available || data.items.length === 0) {
    page.heading(title, undefined, 20)
    page.paragraph(data ? (data.reason ?? 'No data for this section.') : LOAD_FAILED, { color: MUTED })
    return
  }
  const { items, currency, total } = data
  page.heading(title, `By revenue · top ${formatNumber(items.length)} of ${formatNumber(total)}`, 72)
  const numbers = showQuantity ? 4 : 3
  const columns: Column[] = [
    { header: entity, width: WIDTH - 85 * numbers },
    { header: 'Revenue', width: 85, right: true },
    { header: 'Share', width: 85, right: true },
    ...(showQuantity ? [{ header: 'Units', width: 85, right: true }] : []),
    { header: 'Sales records', width: 85, right: true },
  ]
  page.table(
    columns,
    items.map((item) => [
      item.name,
      formatMoney(item.revenue, currency),
      formatPercent(item.share),
      ...(showQuantity ? [formatNumber(item.quantity)] : []),
      formatNumber(item.records),
    ]),
  )
}

function drawDistribution(page: ReportCanvas, distribution: Distribution | null) {
  if (!distribution || !distribution.available || distribution.bins.length === 0) {
    page.heading('Sales distribution', undefined, 20)
    page.paragraph(distribution ? (distribution.reason ?? 'No data for this section.') : LOAD_FAILED, { color: MUTED })
    return
  }
  const { bins, currency, basis, median } = distribution
  const noun = basis === 'transaction' ? 'transaction' : 'sales record'
  const height = 120
  page.heading('Sales distribution', `Number of ${noun}s by value · median ${formatMoney(median, currency)}`, height + 40)
  const axes = drawAxes(page, height, 0, Math.max(...bins.map((bin) => bin.count)), formatNumber, 1)
  const band = (axes.right - axes.left) / bins.length
  const labelEvery = Math.ceil(bins.length / 8)
  bins.forEach((bin, i) => {
    const x = axes.left + band * i
    const y = axes.toY(bin.count)
    page.ctx.fillStyle = SERIES
    page.ctx.fillRect(x + band * 0.1, y, band * 0.8, axes.bottom - y)
    if (i % labelEvery === 0) {
      page.text(formatMoney(bin.start, currency, true), x + band * 0.1, axes.bottom + 13, { size: 8, color: MUTED }, band * labelEvery - 4)
    }
  })
  page.y = axes.bottom + 22
}

export function drawReport(report: DashboardReport): HTMLCanvasElement[] {
  const { summary } = report
  const page = new ReportCanvas()
  page.ctx.fillStyle = ACCENT
  page.ctx.fillRect(MARGIN, page.y, 36, 3)
  page.y += 30
  page.text('Sales report', MARGIN, page.y, { size: 22, weight: 600 })
  page.y += 19
  page.text(report.businessName, MARGIN, page.y, { size: 12, weight: 500 })
  page.y += 4
  page.paragraph(
    `${summary.dataset.spreadsheet_name} · ${summary.dataset.sheet_name} · ${formatDay(summary.date_range.start)} – ${formatDay(summary.date_range.end)}`,
    { size: 9.5, color: MUTED },
  )

  drawSummary(page, summary)
  drawTrend(page, report.trend, report.trendUnavailableReason)
  report.breakdowns.forEach((breakdown) => drawBreakdown(page, breakdown))
  drawDistribution(page, report.distribution)

  const created = `Bizlytics AI · Created ${formatDateTime(new Date().toISOString())}`
  page.pages.forEach((canvas, i) => {
    page.ctx = canvas.getContext('2d') as CanvasRenderingContext2D
    page.text(created, MARGIN, PAGE_HEIGHT - 26, { size: 8, color: MUTED }, WIDTH - 80)
    page.text(`Page ${i + 1} of ${page.pages.length}`, MARGIN + WIDTH, PAGE_HEIGHT - 26, { size: 8, color: MUTED, align: 'right' })
  })
  return page.pages
}

async function toImage(canvas: HTMLCanvasElement): Promise<PageImage> {
  const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.92))
  if (!blob) throw new Error('The page could not be drawn')
  return { jpeg: new Uint8Array(await blob.arrayBuffer()), width: canvas.width, height: canvas.height }
}

function reportFileName(businessName: string, now = new Date()): string {
  const name = businessName.replace(/[\\/:*?"<>|]/g, '').replace(/\s+/g, ' ').trim() || 'Bizlytics'
  const day = [now.getFullYear(), now.getMonth() + 1, now.getDate()].map((n) => String(n).padStart(2, '0')).join('-')
  return `${name} sales report ${day}.pdf`
}

export async function downloadDashboardReport(report: DashboardReport): Promise<void> {
  // Canvas text does not wait for web fonts; a missing font only means the fallback is used.
  await Promise.allSettled([400, 500, 600].map((weight) => document.fonts?.load(`${weight} 12px 'Geist Variable'`)))
  const images = await Promise.all(drawReport(report).map(toImage))
  const url = URL.createObjectURL(buildPdf(images, `${report.businessName} sales report`))
  const link = document.createElement('a')
  link.href = url
  link.download = reportFileName(report.businessName)
  document.body.append(link)
  link.click()
  link.remove()
  // Give the browser time to start reading the file before releasing it.
  setTimeout(() => URL.revokeObjectURL(url), 60_000)
}
