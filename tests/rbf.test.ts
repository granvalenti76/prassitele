// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

import { describe, expect, it } from 'vitest'
import type { Vec3 } from '../src/renderer/src/math'
import { rbfAt, solveRbf, wendland } from '../src/renderer/src/rbf'

const close = (a: Vec3, b: Vec3, digits = 4): void => a.forEach((v, i) => expect(v).toBeCloseTo(b[i], digits))

describe('wendland', () => {
  it('is 1 at the centre, 0 from the support radius on, and decreasing', () => {
    expect(wendland(0)).toBe(1)
    expect(wendland(1)).toBe(0)
    expect(wendland(2)).toBe(0)
    let last = 1
    for (let r = 0.05; r < 1; r += 0.05) {
      const w = wendland(r)
      expect(w).toBeLessThan(last)
      last = w
    }
  })
})

describe('solveRbf', () => {
  const centers = [
    { at: [0, 1, 0] as Vec3, delta: [0, 0.3, 0] as Vec3 },
    { at: [0.3, 0.9, 0.2] as Vec3, delta: [0.1, 0, -0.05] as Vec3 },
    { at: [0, 0.6, 0] as Vec3, delta: [0, 0, 0] as Vec3 }, // pin
    { at: [-0.4, 0.8, 0.1] as Vec3, delta: [0, 0, 0] as Vec3 } // pin
  ]

  it('moves every handle by its displacement and keeps the pins still', () => {
    const s = solveRbf(centers, 0.8)!
    expect(s).not.toBeNull()
    expect(s.count).toBe(4)
    for (const c of centers) close(rbfAt(s, c.at), c.delta)
  })

  it('moves nothing outside the support', () => {
    const s = solveRbf(centers, 0.5)!
    expect(rbfAt(s, [3, 3, 3])).toEqual([0, 0, 0])
    // The bounding sphere holds every support.
    for (const c of centers) {
      const d = Math.hypot(...(c.at.map((v, i) => v - s.sphere.center[i]) as Vec3))
      expect(d + 0.5).toBeLessThanOrEqual(s.sphere.radius + 1e-9)
    }
  })

  it('lays out the GPU buffer as centre, radius, weight, 0', () => {
    const s = solveRbf(centers.slice(0, 1), 0.5)!
    // A single centre: weight = displacement (φ(0) = 1, plus the tiny ridge).
    expect(Array.from(s.data.subarray(0, 4))).toEqual([0, 1, 0, 0.5])
    close([s.data[4], s.data[5], s.data[6]], [0, 0.3, 0], 5)
    expect(s.data[7]).toBe(0)
  })

  it('merges nothing by itself: conflicting centres very close together blow the field up', () => {
    // agent.ts refuses handles and pins closer than DEFORM_MIN_GAP · reach that ask for different
    // moves before calling the solver; this test pins down why that guard is needed.
    const s = solveRbf([{ at: [0, 0, 0], delta: [0.1, 0, 0] }, { at: [0.001, 0, 0], delta: [0, 0.1, 0] }], 0.5)!
    expect(s).not.toBeNull()
    const far = rbfAt(s, [0.1, 0.05, 0])
    expect(Math.hypot(...far)).toBeGreaterThan(1) // far more than the 0.1 asked for
  })
})
