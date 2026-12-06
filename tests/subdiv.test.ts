// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

import { describe, expect, it } from 'vitest'
import { createQuadSphere } from '../src/renderer/src/mesh'
import { parseObj } from '../src/renderer/src/obj'
import { buildSubdivTopology, createLevel, divide, prolongMask, stepDown, stepUp } from '../src/renderer/src/subdiv'
import { manifoldProblems, radiusRange, signedVolume } from './helpers'

const PYRAMID = `# Prassitele
v -1 -1 0
v 1 -1 0
v 1 1 0
v -1 1 0
v 0 0 1.4
f 1 4 3 2
f 1 2 5
f 2 3 5
f 3 4 5
f 4 1 5`

describe('Catmull-Clark', () => {
  it('splits each quad in four and keeps the coarse vertices first', () => {
    const m = createQuadSphere(4)
    const t = buildSubdivTopology(m)
    const E = t.edges.length / 2
    expect(E).toBe(2 * m.quadCount)
    expect(t.fine.quadCount).toBe(4 * m.quadCount)
    expect(t.fine.vertexCount).toBe(m.vertexCount + E + m.quadCount)
    expect(t.coarseVertexCount).toBe(m.vertexCount)
  })

  it('keeps a sphere closed, outward and slightly inside it', () => {
    let level = createLevel(createQuadSphere(4), null)
    for (let i = 0; i < 2; i++) {
      level = divide(level)
      expect(manifoldProblems(level.mesh.quads)).toEqual([])
      expect(signedVolume(level.mesh)).toBeGreaterThan(0)
    }
    const [lo, hi] = radiusRange(level.mesh)
    expect(hi).toBeLessThanOrEqual(1 + 1e-5)
    expect(lo).toBeGreaterThan(0.95)
  })

  it('turns triangles into quads (mixed mesh)', () => {
    const [{ mesh }] = parseObj(PYRAMID)
    const fine = divide(createLevel(mesh, null))
    // 1 quad → 4, 4 triangles → 3 each.
    expect(fine.mesh.quadCount).toBe(4 + 4 * 3)
    for (let f = 0; f < fine.mesh.quadCount; f++) expect(fine.mesh.quads[f * 4 + 3]).not.toBe(fine.mesh.quads[f * 4 + 2])
  })
})

describe('levels', () => {
  it('stepDown then stepUp gives back the sculpted fine level', () => {
    const coarse = createLevel(createQuadSphere(3), null)
    const fine = divide(coarse)
    // "Sculpt" the fine level: a bump on top and a twist.
    const P = fine.mesh.positions
    for (let v = 0; v < fine.mesh.vertexCount; v++) {
      const y = P[v * 4 + 1]
      P[v * 4 + 1] += 0.2 * Math.max(0, y) ** 4
      P[v * 4] += 0.05 * Math.sin(7 * P[v * 4 + 2])
    }
    const sculpted = P.slice()
    stepDown(coarse, fine)
    expect(fine.detail).not.toBeNull()
    stepUp(coarse, fine)
    for (let i = 0; i < sculpted.length; i++) expect(fine.mesh.positions[i]).toBeCloseTo(sculpted[i], 4)
  })

  it('carries a coarse edit up to the fine level, with the detail on top', () => {
    const coarse = createLevel(createQuadSphere(3), null)
    const fine = divide(coarse)
    stepDown(coarse, fine)
    // Move the whole coarse cage: the fine level must follow.
    for (let v = 0; v < coarse.mesh.vertexCount; v++) coarse.mesh.positions[v * 4 + 1] += 0.5
    const before = fine.mesh.positions.slice()
    stepUp(coarse, fine)
    for (let v = 0; v < fine.mesh.vertexCount; v++) expect(fine.mesh.positions[v * 4 + 1] - before[v * 4 + 1]).toBeCloseTo(0.5, 4)
  })

  it('prolongs the mask: corners kept, edge and face points averaged', () => {
    const m = createQuadSphere(2)
    const t = buildSubdivTopology(m)
    const mask = new Float32Array(m.vertexCount).map((_, i) => (i % 2 ? 1 : 0))
    const out = prolongMask(t, mask)
    expect(out.length).toBe(t.fine.vertexCount)
    expect(Array.from(out.subarray(0, m.vertexCount))).toEqual(Array.from(mask))
    const N = m.vertexCount
    expect(out[N]).toBeCloseTo((mask[t.edges[0]] + mask[t.edges[1]]) / 2)
    for (const v of out) expect(v >= 0 && v <= 1).toBe(true)
  })
})
