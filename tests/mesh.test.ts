// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

import { describe, expect, it } from 'vitest'
import { buildAdjacency, createQuadCylinder, createQuadSphere, mirrorX, packCsr } from '../src/renderer/src/mesh'
import { manifoldProblems, radiusRange, signedVolume, vertex } from './helpers'

describe('createQuadSphere', () => {
  it.each([1, 4, 13])('n = %i: 6n² quads, closed and outward, on the unit sphere', (n) => {
    const m = createQuadSphere(n)
    expect(m.quadCount).toBe(6 * n * n)
    // Euler for a closed quad mesh: V − E + F = 2 with E = 2F.
    expect(m.vertexCount).toBe(m.quadCount + 2)
    expect(manifoldProblems(m.quads)).toEqual([])
    expect(signedVolume(m)).toBeGreaterThan(0)
    const [lo, hi] = radiusRange(m)
    expect(lo).toBeCloseTo(1, 5)
    expect(hi).toBeCloseTo(1, 5)
  })

  it('stores w = 1 for every vertex', () => {
    const m = createQuadSphere(3)
    for (let v = 0; v < m.vertexCount; v++) expect(m.positions[v * 4 + 3]).toBe(1)
  })
})

describe('createQuadCylinder', () => {
  it('is a closed, outward quad mesh that fits the unit sphere', () => {
    const m = createQuadCylinder(4)
    expect(manifoldProblems(m.quads)).toEqual([])
    expect(signedVolume(m)).toBeGreaterThan(0)
    expect(radiusRange(m)[1]).toBeLessThanOrEqual(1 + 1e-6)
    for (let f = 0; f < m.quadCount; f++) expect(m.quads[f * 4 + 3]).not.toBe(m.quads[f * 4 + 2])
  })

  it('has volume close to π r² h', () => {
    const m = createQuadCylinder(12)
    expect(signedVolume(m)).toBeCloseTo(Math.PI * 0.6 * 0.6 * 1.6, 1)
  })
})

describe('mirrorX', () => {
  it('negates x, keeps the faces facing out and leaves the source alone', () => {
    const m = createQuadSphere(3)
    for (let v = 0; v < m.vertexCount; v++) m.positions[v * 4] += 2 // move it off the axis
    const before = m.positions.slice()
    const r = mirrorX(m)
    expect(m.positions).toEqual(before)
    for (let v = 0; v < m.vertexCount; v++) {
      const [x, y, z] = vertex(m, v)
      expect(vertex(r, v)).toEqual([-x, y, z])
    }
    expect(manifoldProblems(r.quads)).toEqual([])
    expect(signedVolume(r)).toBeCloseTo(signedVolume(m), 6)
  })
})

describe('adjacency', () => {
  it('packs CSR with absolute offsets', () => {
    const csr = packCsr(3, (push) => {
      push(0, 7)
      push(2, 8)
      push(2, 9)
    })
    expect(Array.from(csr.subarray(0, 4))).toEqual([4, 5, 5, 7])
    expect(Array.from(csr.subarray(4))).toEqual([7, 8, 9])
  })

  it('gives every vertex of the sphere 3 or 4 faces and as many neighbours', () => {
    const m = createQuadSphere(5)
    const { vertexFaces, vertexNeighbors } = buildAdjacency(m)
    let corners = 0
    for (let v = 0; v < m.vertexCount; v++) {
      const faces = vertexFaces[v + 1] - vertexFaces[v]
      const nbs = vertexNeighbors[v + 1] - vertexNeighbors[v]
      expect([3, 4]).toContain(faces)
      expect(nbs).toBe(faces)
      if (faces === 3) corners++
    }
    expect(corners).toBe(8) // the cube's corners
  })
})
