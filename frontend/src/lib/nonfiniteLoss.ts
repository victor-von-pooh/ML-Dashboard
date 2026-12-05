// ML-Found が loss が nan か無限大になって止めたときのエラーの文 (「<phase> の loss が nan になりました」)
const NONFINITE_LOSS = /の loss が (nan|inf|-inf) になりました/

/** 実験のエラーが, loss が nan か無限大になって止まったものか */
export function isNonfiniteLoss(error: string | null | undefined): boolean {
  return error != null && NONFINITE_LOSS.test(error)
}
