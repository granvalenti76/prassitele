// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

import { describe, expect, it } from 'vitest'
import { createQuadSphere } from '../src/renderer/src/mesh'
import { adjacency, changedRegion, roughness, rowBand, silhouette, type Targets } from '../src/renderer/src/score'
import { divide, createLevel } from '../src/renderer/src/subdiv'

const sphere = () => divide(divide(createLevel(createQuadSphere(8), null))).mesh

describe('silhouette', () => {
  const m = sphere()
  const half = (y: number) => Math.sqrt(1 - y * y)

  it('is zero against the sphere’s own outline', () => {
    const t: Targets = {
      front: [-0.5, 0, 0.5].map((y) => ({ y, half: half(y) })),
      side: [-0.5, 0, 0.5].map((y) => ({ y, front: half(y), back: -half(y) })),
      top: [-0.5, 0.5].map((z) => ({ z, half: half(z) })),
      tolerance: 0.03
    }
    const r = silhouette(m.positions, 4, t)
    expect(r.mean).toBe(0)
    expect(r.asymmetry).toBeLessThan(1e-3)
    for (const row of [...r.rows.front, ...r.rows.side, ...r.rows.top]) expect(Math.abs(row.diff!)).toBeLessThan(0.03)
  })

  it('reports how far a row is beyond the tolerance', () => {
    const r = silhouette(m.positions, 4, { front: [{ y: 0, half: 1.2 }], side: [], top: [], tolerance: 0.05 })
    const row = r.rows.front[0]
    // Catmull-Clark pulls the sphere slightly inside radius 1.
    expect(row.sculpt).toBeGreaterThan(0.98)
    expect(row.sculpt).toBeLessThanOrEqual(1)
    expect(row.diff).toBeCloseTo(row.sculpt! - 1.2, 6)
    expect(row.excess).toBeCloseTo(Math.abs(row.diff!) - 0.05, 6)
    expect(r.mean).toBeCloseTo(row.excess, 6)
  })

  it('charges the whole target for an empty row', () => {
    const r = silhouette(m.positions, 4, { front: [{ y: 5, half: 0.4 }], side: [], top: [], tolerance: 0.05 })
    expect(r.rows.front[0].sculpt).toBeNull()
    expect(r.rows.front[0].excess).toBeCloseTo(0.4)
  })

  it('reads a band narrower than the tolerance', () => {
    expect(rowBand(0.05)).toBeLessThan(0.05)
  })
})

describe('roughness', () => {
  it('is larger on a noisy surface than on a smooth one', () => {
    const m = sphere()
    const adj = adjacency(m.quads, m.vertexCount)
    const smooth = roughness(m.positions, 4, adj, null)
    const noisy = m.positions.slice()
    for (let v = 0; v < m.vertexCount; v++) {
      const k = 1 + 0.01 * Math.sin(v * 12.9898)
      for (let c = 0; c < 3; c++) noisy[v * 4 + c] *= k
    }
    const rough = roughness(noisy, 4, adj, null)
    expect(smooth.count).toBe(m.vertexCount)
    expect(rough.rms).toBeGreaterThan(smooth.rms * 3)
    expect(rough.p99).toBeGreaterThanOrEqual(rough.rms)
  })

  it('finds the changed region', () => {
    const m = sphere()
    const adj = adjacency(m.quads, m.vertexCount)
    const b = m.positions.slice()
    b[7 * 4 + 1] += 0.1
    const region = changedRegion(m.positions, b, 4, adj, 1e-4)
    expect(region.has(7)).toBe(true)
    expect(region.size).toBeLessThan(m.vertexCount / 10)
  })
})
