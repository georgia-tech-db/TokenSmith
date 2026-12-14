import type { ReviewClaim, ReviewVerdict } from './app-state'

export type ReviewGroup = ReviewVerdict | 'mixed'

export function reviewGroup(claim: ReviewClaim): ReviewGroup {
  if (claim.verdict === 'background' || claim.verdict === 'unchecked') return claim.verdict
  if (claim.supportedConfidence !== undefined &&
      (claim.supportedConfidence >= 0.5) !== (claim.verdict === 'supported')) return 'mixed'
  return claim.verdict
}

export function isFlaggedReviewGroup(group: ReviewGroup): boolean {
  return group === 'contradicted' || group === 'unsupported' || group === 'mixed'
}
