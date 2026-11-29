import { describe, expect, it } from 'vitest'
import { SECONDS_PER_PREDICT, estimateScoredSeconds, estimateSeconds, roughly, secondsPerPredictOf } from '../pages/hospital/format'

describe('estimateSeconds', () => {
  it('is (rows + 2 x min(rows, action_sample)) x 0.09 s', () => {
    expect(SECONDS_PER_PREDICT).toBe(0.09)
    expect(estimateSeconds(280, 60)).toBeCloseTo(36, 6) // the default run: 280 + 120 = 400 predicts
    expect(estimateSeconds(600, 60)).toBeCloseTo(64.8, 6) // the largest run: 600 + 120 = 720 predicts
  })

  it('re-scores every row, not more, when the forecast has fewer rows than the sample', () => {
    expect(estimateSeconds(10, 60)).toBeCloseTo(2.7, 6) // 10 + 2 x 10 = 30 predicts
    expect(estimateSeconds(0, 60)).toBe(0)
  })

  it('grows with the sample cap only up to the number of rows', () => {
    expect(estimateSeconds(100, 150)).toBeCloseTo(estimateSeconds(100, 100), 6)
    expect(estimateSeconds(100, 30)).toBeLessThan(estimateSeconds(100, 100))
  })
})

describe('estimateSeconds with the server timing', () => {
  it('scales with a custom seconds_per_predict: 0.2 s (V4) is twice the 0.1 s of the same predicts', () => {
    expect(estimateSeconds(280, 60, 0.2)).toBeCloseTo(80, 6) // 400 predicts x 0.2 s
    expect(estimateSeconds(280, 60, 0.2) / estimateSeconds(280, 60, 0.1)).toBeCloseTo(2, 6)
    expect(estimateSeconds(280, 60, 0.09)).toBeCloseTo(estimateSeconds(280, 60), 6)
  })

  it('secondsPerPredictOf falls back to the default when the server sends no timing', () => {
    expect(secondsPerPredictOf({ timing: { seconds_per_predict: 0.2 } })).toBe(0.2)
    expect(secondsPerPredictOf({})).toBe(SECONDS_PER_PREDICT)
    expect(secondsPerPredictOf(null)).toBe(SECONDS_PER_PREDICT)
  })
})

describe('estimateScoredSeconds', () => {
  it('is rows x passes x seconds per predict', () => {
    expect(estimateScoredSeconds(200)).toBeCloseTo(18, 6) // 1 pass x 0.09 s
    expect(estimateScoredSeconds(200, 2)).toBeCloseTo(36, 6) // champion and challenger
    expect(estimateScoredSeconds(200, 2, 0.2)).toBeCloseTo(80, 6)
    expect(estimateScoredSeconds(0, 2)).toBe(0)
  })
})

describe('roughly', () => {
  it('rounds to whole seconds and never says less than 1', () => {
    expect(roughly(36)).toBe('roughly 36 seconds')
    expect(roughly(0.2)).toBe('roughly 1 second')
    expect(roughly(64.8)).toBe('roughly 65 seconds')
  })
})

describe('estimateSeconds with the server timing', () => {
  it('scales with a custom seconds_per_predict: 0.2 s (V4) is twice the 0.1 s of the same predicts', () => {
    expect(estimateSeconds(280, 60, 0.2)).toBeCloseTo(80, 6) // 400 predicts x 0.2 s
    expect(estimateSeconds(280, 60, 0.2) / estimateSeconds(280, 60, 0.1)).toBeCloseTo(2, 6)
    expect(estimateSeconds(280, 60, 0.09)).toBeCloseTo(estimateSeconds(280, 60), 6)
  })

  it('secondsPerPredictOf falls back to the default when the server sends no timing', () => {
    expect(secondsPerPredictOf({ timing: { seconds_per_predict: 0.2 } })).toBe(0.2)
    expect(secondsPerPredictOf({})).toBe(SECONDS_PER_PREDICT)
    expect(secondsPerPredictOf(null)).toBe(SECONDS_PER_PREDICT)
  })
})

describe('estimateScoredSeconds', () => {
  it('is rows x passes x seconds per predict', () => {
    expect(estimateScoredSeconds(200)).toBeCloseTo(18, 6) // 1 pass x 0.09 s
    expect(estimateScoredSeconds(200, 2)).toBeCloseTo(36, 6) // champion and challenger
    expect(estimateScoredSeconds(200, 2, 0.2)).toBeCloseTo(80, 6)
    expect(estimateScoredSeconds(0, 2)).toBe(0)
  })
})

describe('roughly', () => {
  it('rounds to whole seconds and never says less than 1', () => {
    expect(roughly(36)).toBe('roughly 36 seconds')
    expect(roughly(0.2)).toBe('roughly 1 second')
    expect(roughly(64.8)).toBe('roughly 65 seconds')
  })
})
