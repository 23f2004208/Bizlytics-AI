import { ChevronLeft, ChevronRight } from 'lucide-react'
import { formatNumber } from '../../utils/format'
import { Button } from '../ui/Button'

interface PaginationProps {
  page: number
  pageSize: number
  total: number
  /** What is being counted, e.g. "users". */
  noun: string
  onPage: (page: number) => void
}

/** "Showing 26–50 of 137 users" with previous / next; rendered only when there is more than one page. */
export function Pagination({ page, pageSize, total, noun, onPage }: PaginationProps) {
  const pages = Math.max(1, Math.ceil(total / pageSize))
  if (total <= pageSize && page === 1) return null
  const first = total === 0 ? 0 : (page - 1) * pageSize + 1
  const last = Math.min(page * pageSize, total)
  return (
    <nav className="flex flex-wrap items-center justify-between gap-3 px-5 py-3 text-sm" aria-label={`Pages of ${noun}`}>
      <p className="text-muted">
        Showing {formatNumber(first)}–{formatNumber(last)} of {formatNumber(total)} {noun}
      </p>
      <div className="flex items-center gap-2">
        <Button size="sm" variant="secondary" disabled={page <= 1} onClick={() => onPage(page - 1)} icon={<ChevronLeft className="size-4" />}>
          Previous
        </Button>
        <span className="font-mono text-muted tabular-nums">
          Page {page} of {pages}
        </span>
        <Button size="sm" variant="secondary" disabled={page >= pages} onClick={() => onPage(page + 1)}>
          Next
          <ChevronRight className="size-4" />
        </Button>
      </div>
    </nav>
  )
}
