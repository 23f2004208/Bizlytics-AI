import { MessageCircleQuestionMark, Send } from 'lucide-react'
import { useRef, useState, type FormEvent } from 'react'
import { ApiError, errorMessage } from '../../services/apiClient'
import { aiService } from '../../services/bizlyticsApi'
import type { AskAnswer } from '../../types/api'
import { formatDateTime } from '../../utils/format'
import { MAX_QUESTION_LENGTH, SUGGESTED_QUESTIONS } from '../../utils/insights'
import { Button } from '../ui/Button'
import { Card, CardBody, CardHeader } from '../ui/Card'
import { Alert, Badge } from '../ui/Feedback'
import { EvidenceList } from './InsightCard'

interface Exchange {
  id: number
  question: string
  answer: AskAnswer | null
  error: string | null
}

interface AskPanelProps {
  sourceId: number
  /** False until this dataset's insights (and so the evidence the answers come from) are ready. */
  ready: boolean
}

function Answer({ answer }: { answer: AskAnswer }) {
  return (
    <div className="space-y-3">
      {answer.insufficient && <Badge tone="neutral">The computed analytics can’t answer this</Badge>}
      <p className="text-sm whitespace-pre-line text-ink">{answer.answer}</p>
      {answer.notes.map((note) => (
        <p key={note} className="text-xs text-muted">
          {note}
        </p>
      ))}
      <EvidenceList evidence={answer.evidence} label="Evidence used" />
      <p className="text-xs text-muted">
        {answer.answered_by === 'model'
          ? `Worded by the language model${answer.language_model.model ? ` ${answer.language_model.model}` : ''} and checked against the evidence`
          : 'Quoted from your computed analytics, without a language model'}
        {' · '}
        {formatDateTime(answer.generated_at)}
      </p>
    </div>
  )
}

/**
 * Ask Bizlytics. Each question is answered on its own from the evidence already
 * computed for this dataset; nothing is remembered between questions and nothing
 * outside that evidence is used.
 */
export function AskPanel({ sourceId, ready }: AskPanelProps) {
  const [question, setQuestion] = useState('')
  const [exchanges, setExchanges] = useState<Exchange[]>([])
  const [asking, setAsking] = useState(false)
  const nextId = useRef(1)

  async function ask(text: string) {
    const trimmed = text.trim()
    if (trimmed.length < 3 || asking || !ready) return
    const id = nextId.current++
    setExchanges((previous) => [...previous, { id, question: trimmed, answer: null, error: null }])
    setQuestion('')
    setAsking(true)
    try {
      const answer = await aiService.ask(sourceId, trimmed)
      setExchanges((previous) => previous.map((item) => (item.id === id ? { ...item, answer } : item)))
    } catch (error) {
      const message =
        error instanceof ApiError && error.code === 'VALIDATION_ERROR'
          ? 'Please ask a question between 3 and 500 characters.'
          : errorMessage(error)
      setExchanges((previous) => previous.map((item) => (item.id === id ? { ...item, error: message } : item)))
    } finally {
      setAsking(false)
    }
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    void ask(question)
  }

  return (
    <Card>
      <CardHeader
        icon={<MessageCircleQuestionMark className="size-5" />}
        title="Ask Bizlytics"
        description="Answers come only from the analytics computed for this sheet, and show the evidence they use. Each question is answered on its own."
      />
      <CardBody className="space-y-5">
        {!ready && (
          <Alert tone="info">Questions can be answered once this dataset’s insights have been prepared.</Alert>
        )}

        {exchanges.length === 0 ? (
          <div>
            <p className="text-sm font-medium">Try one of these</p>
            <ul className="mt-2 flex flex-wrap gap-2">
              {SUGGESTED_QUESTIONS.map((suggestion) => (
                <li key={suggestion}>
                  <button
                    type="button"
                    disabled={!ready || asking}
                    onClick={() => void ask(suggestion)}
                    className="rounded-full border border-muted/25 px-3 py-1.5 text-sm text-ink hover:bg-canvas/70 disabled:cursor-not-allowed disabled:opacity-60"
                  >
                    {suggestion}
                  </button>
                </li>
              ))}
            </ul>
          </div>
        ) : (
          <ol className="space-y-5" aria-label="Questions and answers">
            {exchanges.map((exchange) => (
              <li key={exchange.id} className="space-y-3">
                <p className="ml-auto w-fit max-w-[85%] rounded-2xl rounded-br-sm bg-surface/60 px-4 py-2 text-sm font-medium">
                  {exchange.question}
                </p>
                <div className="rounded-2xl rounded-bl-sm border border-muted/15 px-4 py-3" aria-live="polite">
                  {exchange.answer && <Answer answer={exchange.answer} />}
                  {exchange.error && <p className="text-sm text-danger">{exchange.error}</p>}
                  {!exchange.answer && !exchange.error && (
                    <p className="text-sm text-muted" role="status">
                      Looking through your analytics…
                    </p>
                  )}
                </div>
              </li>
            ))}
          </ol>
        )}

        <form onSubmit={submit} className="flex flex-col gap-2 sm:flex-row" noValidate>
          <label htmlFor="ask-question" className="sr-only">
            Your question
          </label>
          <input
            id="ask-question"
            type="text"
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            maxLength={MAX_QUESTION_LENGTH}
            disabled={!ready}
            placeholder="Ask about your sales, products, forecast or customers"
            autoComplete="off"
            className="h-10 min-w-0 flex-1 glass rounded-lg border border-muted/25 px-3.5 text-sm placeholder:text-muted disabled:cursor-not-allowed disabled:opacity-60"
          />
          <Button type="submit" loading={asking} disabled={!ready || question.trim().length < 3} icon={<Send className="size-4" />}>
            Ask
          </Button>
        </form>
      </CardBody>
    </Card>
  )
}
