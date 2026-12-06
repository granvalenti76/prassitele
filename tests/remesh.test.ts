// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

import { describe, expect, it } from 'vitest'
import { createQuadCylinder, createQuadSphere } from '../src/renderer/src/mesh'
import { blendCreases, remesh } from '../src/renderer/src/remesh'
import { manifoldProblems, radiusRange, signedVolume } from './helpers'

const source = (m = createQuadSphere(10)) => ({ positions: m.positions, stride: 4, quads: m.quads })

describe('remesh', () => {
  it('gives a closed, outward surface near the target count that stays on the sphere', () => {
    const sphere = createQuadSphere(10)
    const { mesh } = remesh(source(sphere), 3000)
    expect(manifoldProblems(mesh.quads)).toEqual([])
    expect(Math.abs(signedVolume(mesh) / signedVolume(sphere) - 1)).toBeLessThan(0.02)
    expect(mesh.quadCount).toBeGreaterThan(3000 * 0.5)
    expect(mesh.quadCount).toBeLessThan(3000 * 1.5)
    const [lo, hi] = radiusRange(mesh)
    expect(lo).toBeGreaterThan(0.97)
    expect(hi).toBeLessThan(1.03)
  })

  it('reports progress up to 1', () => {
    const seen: number[] = []
    remesh(source(), 1500, (f) => seen.push(f))
    expect(seen.length).toBeGreaterThan(0)
    expect(Math.max(...seen)).toBeLessThanOrEqual(1)
  })

  it('keeps the flat caps and edges of a cylinder roughly in place', () => {
    const cylinder = createQuadCylinder(8)
    const { mesh } = remesh(source(cylinder), 3000)
    expect(manifoldProblems(mesh.quads)).toEqual([])
    expect(Math.abs(signedVolume(mesh) / signedVolume(cylinder) - 1)).toBeLessThan(0.03)
  })

  it('refuses an open mesh', () => {
    const m = createQuadSphere(4)
    const open = { ...source(m), quads: m.quads.slice(4) } // one face missing
    expect(() => remesh(open, 1000)).toThrow(/open/)
  })

  it('closes a narrow gap between two parts when asked', () => {
    // Two spheres of radius 0.5, 0.04 apart: separate without closing, one solid with it.
    const a = createQuadSphere(8), b = createQuadSphere(8)
    const n = a.vertexCount
    const positions = new Float32Array(n * 8)
    for (let v = 0; v < n; v++) {
      positions.set([a.positions[v * 4] * 0.5 - 0.52, a.positions[v * 4 + 1] * 0.5, a.positions[v * 4 + 2] * 0.5, 1], v * 4)
      positions.set([b.positions[v * 4] * 0.5 + 0.52, b.positions[v * 4 + 1] * 0.5, b.positions[v * 4 + 2] * 0.5, 1], (n + v) * 4)
    }
    const quads = new Uint32Array(a.quads.length * 2)
    quads.set(a.quads)
    quads.set(b.quads.map((i) => i + n), a.quads.length)
    const src = { positions, stride: 4, quads }
    const apart = remesh(src, 4000).mesh
    const closed = remesh(src, 4000, () => {}, 0.05).mesh
    const components = (m: typeof apart): number => {
      const parent = Array.from({ length: m.vertexCount }, (_, i) => i)
      const find = (x: number): number => (parent[x] === x ? x : (parent[x] = find(parent[x])))
      for (let f = 0; f < m.quads.length; f += 4) for (let k = 1; k < 4; k++) parent[find(m.quads[f + k])] = find(m.quads[f])
      return new Set(Array.from({ length: m.vertexCount }, (_, i) => find(i))).size
    }
    expect(components(apart)).toBe(2)
    expect(components(closed)).toBe(1)
    expect(manifoldProblems(closed.quads)).toEqual([])
  })
})

describe('blendCreases', () => {
  it('leaves a smooth sphere almost unchanged', () => {
    const { mesh } = remesh(source(), 2000)
    const before = mesh.positions.slice()
    blendCreases(mesh, 0.08)
    let worst = 0
    for (let i = 0; i < before.length; i++) worst = Math.max(worst, Math.abs(before[i] - mesh.positions[i]))
    expect(worst).toBeLessThan(0.02)
  })
})
