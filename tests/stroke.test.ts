// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

import { describe, expect, it } from 'vitest'
import { StrokeSampler } from '../src/renderer/src/stroke'

const pt = (x: number, y = 0, pressure = 1) => ({ x, y, pressure, time: 0 })

describe('StrokeSampler', () => {
  it('lays dabs at step × diameter, whatever the input speed', () => {
    const run = (stepsOf: number) => {
      const s = new StrokeSampler({ enabled: false, radius: 0, step: 0.25, smooth: 0 }, 1)
      const dabs = s.begin(pt(0))
      for (let x = stepsOf; x < 400 + stepsOf; x += stepsOf) dabs.push(...s.move(pt(Math.min(x, 400)), 20))
      return dabs
    }
    for (const dabs of [run(1), run(37), run(400)]) {
      expect(dabs.length).toBe(1 + 400 / 10) // spacing = 0.25 · 2 · 20 = 10 px
      for (let i = 1; i < dabs.length; i++) expect(dabs[i].x - dabs[i - 1].x).toBeCloseTo(10, 6)
    }
  })

  it('holds the brush still while the cursor stays on the string, then drags it', () => {
    const s = new StrokeSampler({ enabled: true, radius: 30, step: 0.1, smooth: 0 }, 2)
    s.begin(pt(0))
    expect(s.move(pt(50), 10)).toEqual([]) // string = 30 · dpr 2 = 60 px
    const dabs = s.move(pt(100), 10)
    expect(dabs.length).toBeGreaterThan(0)
    expect(s.bx).toBeCloseTo(40, 6) // 100 − 60
    for (const d of dabs) expect(d.x).toBeLessThanOrEqual(40 + 1e-9)
  })

  it('interpolates pressure along the segment and points the dabs along it', () => {
    const s = new StrokeSampler({ enabled: false, radius: 0, step: 0.5, smooth: 0 }, 1)
    s.begin(pt(0, 0, 0))
    const dabs = s.move({ x: 0, y: 100, pressure: 1, time: 5 }, 10)
    expect(dabs.length).toBe(10)
    for (let i = 1; i < dabs.length; i++) expect(dabs[i].pressure).toBeGreaterThan(dabs[i - 1].pressure)
    expect(dabs.at(-1)!.pressure).toBeCloseTo(1, 6)
    for (const d of dabs) expect([d.dirX, d.dirY]).toEqual([0, 1])
  })
})
