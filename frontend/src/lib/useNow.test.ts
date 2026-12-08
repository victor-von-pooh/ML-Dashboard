import { act, renderHook } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { useNow } from './useNow'

afterEach(() => {
  vi.useRealTimers()
})

describe('useNow', () => {
  it('active の間だけ時刻を進め, 外すとタイマーを止める', () => {
    vi.useFakeTimers()
    vi.setSystemTime(1_000)
    const { result, rerender, unmount } = renderHook(({ active }) => useNow(active), {
      initialProps: { active: false },
    })
    act(() => vi.advanceTimersByTime(3_000))
    expect(result.current).toBe(1_000)

    // 進め始めると, すぐに今の時刻に合わせる
    rerender({ active: true })
    act(() => vi.advanceTimersByTime(0))
    expect(result.current).toBe(4_000)
    act(() => vi.advanceTimersByTime(1_000))
    expect(result.current).toBe(5_000)

    unmount()
    expect(vi.getTimerCount()).toBe(0)
  })
})
