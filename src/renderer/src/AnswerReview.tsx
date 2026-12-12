import { useState } from 'react'
import { Loader2, ShieldCheck } from 'lucide-react'
import type { AnswerReview as AnswerReviewData, ChatSource, ReviewClaim, ReviewVerdict } from '@shared/app-state'
import { MessageText } from './MessageText'
import { isReviewTestedModel } from '@shared/model-catalog'

type ReviewGroup = ReviewVerdict | 'mixed'

const groups: Array<{ verdict: ReviewGroup; title: string }> = [
  { verdict: 'contradicted', title: 'Contradicted by the sources' },
  { verdict: 'unsupported', title: 'Not found in the sources' },
  { verdict: 'supported', title: 'Supported by the sources' },
  { verdict: 'background', title: 'General background' },
  { verdict: 'unchecked', title: 'No verdict returned' },
  { verdict: 'mixed', title: 'The reviewer and its support score disagree' }
]

const countLabels: Record<ReviewGroup, string> = {
  contradicted: 'contradicted',
  unsupported: 'not in sources',
  supported: 'supported',
  background: 'background',
  unchecked: 'unchecked',
  mixed: 'mixed evidence'
}

function groupOf(claim: ReviewClaim): ReviewGroup {
  if (claim.verdict === 'background' || claim.verdict === 'unchecked') return claim.verdict
  if (claim.supportedConfidence !== undefined &&
      (claim.supportedConfidence >= 0.5) !== (claim.verdict === 'supported')) return 'mixed'
  return claim.verdict
}

const titleOf = Object.fromEntries(groups.map(({ verdict, title }) => [verdict, title])) as Record<ReviewGroup, string>

function reviewSummary(claims: ReviewClaim[]): string {
  return groups
    .map(({ verdict }) => [verdict, claims.filter((claim) => groupOf(claim) === verdict).length] as const)
    .filter(([, count]) => count > 0)
    .map(([verdict, count]) => `${count} ${countLabels[verdict]}`)
    .join(' · ')
}

function seconds(ms: number): string {
  return `${(ms / 1000).toFixed(ms < 10_000 ? 1 : 0)} s`
}

export function AnswerReviewPending({ onCancel }: { onCancel?: () => void }) {
  return <div className="answer-review answer-review-pending" role="status">
    <Loader2 className="spin" size={16} aria-hidden="true" />
    <span>Checking sentences against the saved sources…</span>
    {onCancel && <button type="button" onClick={onCancel}>Cancel</button>}
  </div>
}

export function AnswerReview({ review, onOpenSource }: {
  review: AnswerReviewData
  onOpenSource: (source: ChatSource, sources: ChatSource[]) => void
}) {
  const [showCorrection, setShowCorrection] = useState(false)
  const checked = review.claims.filter(claim => claim.verdict !== 'unchecked').length
  return <section className="answer-review" aria-label="Review of this answer">
    <header>
      <ShieldCheck size={17} aria-hidden="true" />
      <h4>Review of this answer</h4>
      <span className="answer-review-summary">{reviewSummary(review.claims)}</span>
    </header>
    <p className="answer-review-caveat">
      {review.sameModel
        ? `Checked by ${review.modelName}, the same model that wrote the answer, so it can repeat the answer's mistakes.`
        : `Checked by ${review.modelName}.`}
      {' '}This is a review, not a guarantee that the answer is correct.
    </p>
    {review.totalSentences !== undefined && <p className="answer-review-caveat">
      Checked {checked} of {review.totalSentences} reviewable prose sentences. Code blocks, tables and headings are excluded.
    </p>}
    {review.sources.some(source => source.promptText === undefined) && <p className="answer-review-caveat">
      This older answer was checked against its saved passages. The original excerpt boundaries are unavailable.
    </p>}
    {!isReviewTestedModel(review.modelName) && <p className="answer-review-warning" role="note">
      This check has only been tested with the Gemma 4 models TokenSmith recommends. With other models its
      verdicts may be unreliable; llama3.2&apos;s were no better than chance.
    </p>}
    <p className="answer-review-text">
      {review.claims.map((claim, index) => {
        const group = groupOf(claim)
        const flagged = group === 'contradicted' || group === 'unsupported' || group === 'mixed'
        const score = claim.supportedConfidence !== undefined && claim.verdict !== 'background' && claim.verdict !== 'unchecked'
          ? ` Support score ${Math.round(claim.supportedConfidence * 100)}/100.` : ''
        return <span key={index}>
          {index > 0 && ' '}
          <span className={flagged ? 'answer-review-flagged' : group === 'supported' ? 'answer-review-supported' : 'answer-review-background'}
            title={`${titleOf[group]}.${score}${claim.note ? ` ${claim.note}` : ''}`}>{claim.claim}</span>
        </span>
      })}
    </p>
    {review.claims.length > 0 &&
      <p className="answer-review-legend"><span className="answer-review-supported">Green</span>: supported by the sources.{' '}
        <span className="answer-review-flagged">Red</span>: may not be supported.</p>}
    {review.claims.some(claim => claim.passages.length > 0) && <details className="answer-review-group">
      <summary>Inspect cited passages</summary>
      <ul>{review.claims.map((claim, index) => claim.passages.length > 0 && <li key={index}>
        <p className="answer-review-claim">{claim.claim}</p>
        {claim.evidence && <blockquote className="answer-review-evidence">{claim.evidence}</blockquote>}
        <div className="answer-review-passages">{claim.passages.map(number => {
          const source = review.sources[number - 1]
          return source && <button type="button" key={number} onClick={() => onOpenSource(source, review.sources)}>
            {source.title}{source.locator && ` · ${source.locator}`}
          </button>
        })}</div>
      </li>)}</ul>
    </details>}
    {review.missingAssumptions.length > 0 && <div className="answer-review-group verdict-assumption">
      <h5>Assumptions the answer relies on</h5>
      <ul>{review.missingAssumptions.map((assumption) => <li key={assumption}><p className="answer-review-claim">{assumption}</p></li>)}</ul>
    </div>}
    {review.correctedExplanation && <div className="answer-review-correction">
      <button type="button" aria-expanded={showCorrection} onClick={() => setShowCorrection((open) => !open)}>
        {showCorrection ? 'Hide corrected explanation' : 'Show corrected explanation'}
      </button>
      {showCorrection && <div className="answer-review-correction-text">
        <p className="answer-review-caveat">Suggested by the reviewer from the sources. The original answer above is unchanged.</p>
        <MessageText text={review.correctedExplanation} />
      </div>}
    </div>}
    <p className="answer-review-footer">Review took {seconds(review.durationMs)}</p>
  </section>
}
