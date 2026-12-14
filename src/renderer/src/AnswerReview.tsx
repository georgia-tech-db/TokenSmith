import { useRef, useState } from 'react'
import { ChevronUp, ShieldCheck } from 'lucide-react'
import type { AnswerReview as AnswerReviewData, ChatSource, ReviewClaim, ReviewVerdict } from '@shared/app-state'
import { SourceCitation } from './SourceCitation'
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

export function AnswerReview({ review, onOpenSource }: {
  review: AnswerReviewData
  onOpenSource: (source: ChatSource, sources: ChatSource[]) => void
}) {
  const [showCorrection, setShowCorrection] = useState(false)
  const details = useRef<HTMLDetailsElement>(null)
  function collapseDetails() {
    if (!details.current) return
    details.current.open = false
    details.current.querySelector('summary')?.focus()
  }
  const checked = review.claims.filter(claim => claim.verdict !== 'unchecked').length
  return <section className="answer-review" aria-label="Verification">
    <header>
      <ShieldCheck size={17} aria-hidden="true" />
      <h4>Verification</h4>
      <span className="answer-review-summary">{reviewSummary(review.claims)}</span>
    </header>
    {review.totalSentences !== undefined && <p className="answer-review-caveat">
      {checked} of {review.totalSentences} {review.totalSentences === 1 ? 'sentence' : 'sentences'} checked
    </p>}
    {review.claims.length > 0 && <details ref={details} className="answer-review-group">
      <summary>Sentence details</summary>
      <ul>{review.claims.map((claim, index) => {
        const group = groupOf(claim)
        return <li key={index}>
          <span className="answer-review-verdict" data-verdict={group}>{titleOf[group]}</span>
          <p className="answer-review-claim"><MessageText inline text={claim.claim} />{' '}
            {claim.passages.map(number => {
              const source = review.sources[number - 1]
              return source && <SourceCitation key={number} source={source}
                onOpen={selected => onOpenSource(selected, review.sources)} />
            })}
          </p>
          {claim.evidence && <blockquote className="answer-review-evidence">{claim.evidence}</blockquote>}
          {claim.note && <p className="answer-review-note">{claim.note}</p>}
          {claim.supportedConfidence !== undefined && group !== 'background' && group !== 'unchecked' &&
            <small>Support score {Math.round(claim.supportedConfidence * 100)}/100</small>}
        </li>
      })}</ul>
      <button type="button" className="answer-review-collapse" aria-label="Collapse verification details" onClick={collapseDetails}>
        <ChevronUp size={14} aria-hidden="true" />Collapse
      </button>
    </details>}
    {review.missingAssumptions.length > 0 && <div className="answer-review-group verdict-assumption">
      <h5>Assumptions</h5>
      <ul>{review.missingAssumptions.map((assumption) => <li key={assumption}><p className="answer-review-claim">{assumption}</p></li>)}</ul>
    </div>}
    {review.correctedExplanation && <div className="answer-review-correction">
      <button type="button" aria-expanded={showCorrection} onClick={() => setShowCorrection((open) => !open)}>
        {showCorrection ? 'Hide corrected explanation' : 'Show corrected explanation'}
      </button>
      {showCorrection && <div className="answer-review-correction-text">
        <MessageText text={review.correctedExplanation} />
      </div>}
    </div>}
    <p className="answer-review-footer">{review.modelName}{review.sameModel && ' · Answer model'} · {seconds(review.durationMs)}</p>
    {review.sources.some(source => source.promptText === undefined) && <p className="answer-review-note">
      Used saved passages. Original excerpt lengths are unavailable.
    </p>}
    {!isReviewTestedModel(review.modelName) && <p className="answer-review-note">
      Accuracy benchmarks cover the recommended Gemma 4 models.
    </p>}
  </section>
}
