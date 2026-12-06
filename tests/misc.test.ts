// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

import { describe, expect, it } from 'vitest'
import { AGENT_TOOLS } from '../src/shared/agentTools'
import { cross, dot, mat4Mul, mat4Ortho, mat4Perspective, normalize, quatAxisAngle, quatFromBasis, quatMul, quatRotate, type Vec3 } from '../src/renderer/src/math'
import { createQuadSphere } from '../src/renderer/src/mesh'
import { createNoise, curveValue, NOISE_LUT_SIZE, noiseUniform } from '../src/renderer/src/noise'
import { buildTiles, NO_VERTEX, TILE_SIZE } from '../src/renderer/src/tiles'
import { createLevel, divide } from '../src/renderer/src/subdiv'

const close = (a: number[], b: number[], digits = 5): void => a.forEach((v, i) => expect(v).toBeCloseTo(b[i], digits))

describe('math', () => {
  it('rotates with quaternions and composes them', () => {
    const q = quatAxisAngle([0, 1, 0], Math.PI / 2)
    close(quatRotate(q, [1, 0, 0]), [0, 0, -1])
    close(quatRotate(quatMul(q, q), [1, 0, 0]), [-1, 0, 0])
  })

  it('rebuilds a rotation from its basis', () => {
    const q = quatAxisAngle(normalize([1, 2, 3]), 0.7)
    const x = quatRotate(q, [1, 0, 0]), y = quatRotate(q, [0, 1, 0]), z = quatRotate(q, [0, 0, 1])
    const r = quatFromBasis(x, y, z)
    const v: Vec3 = [0.3, -0.4, 0.8]
    close(quatRotate(r, v), quatRotate(q, v))
  })

  it('has a right-handed cross product', () => {
    expect(cross([1, 0, 0], [0, 1, 0])).toEqual([0, 0, 1])
    expect(dot(cross([1, 2, 3], [4, 5, 6]), [1, 2, 3])).toBe(0)
  })

  it('maps near and far to the WebGPU depth range', () => {
    const apply = (m: Float32Array, p: number[]) => {
      const o = [0, 1, 2, 3].map((r) => m[r] * p[0] + m[4 + r] * p[1] + m[8 + r] * p[2] + m[12 + r] * p[3])
      return o.map((v) => v / o[3])
    }
    const P = mat4Perspective(1, 1.5, 0.1, 100)
    expect(apply(P, [0, 0, -0.1, 1])[2]).toBeCloseTo(0, 5)
    expect(apply(P, [0, 0, -100, 1])[2]).toBeCloseTo(1, 4)
    const O = mat4Ortho(2, 1, 0.1, 100)
    close(apply(O, [2, 1, -0.1, 1]).slice(0, 3), [1, 1, 0])
    const I = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])
    expect(Array.from(mat4Mul(P, I))).toEqual(Array.from(P))
  })
})

describe('noise curve', () => {
  it('is the identity for the default curve and stays within 0..1', () => {
    for (let x = 0; x <= 1; x += 0.1) expect(curveValue([[0, 0], [1, 1]], x)).toBeCloseTo(x, 6)
    const pts: [number, number][] = [[0, 0], [0.3, 0.9], [0.6, 1], [1, 0]]
    for (let x = 0; x <= 1; x += 0.01) {
      const y = curveValue(pts, x)
      expect(y).toBeGreaterThanOrEqual(0)
      expect(y).toBeLessThanOrEqual(1)
    }
    for (const [x, y] of pts) expect(curveValue(pts, x)).toBeCloseTo(y, 6)
  })

  it('packs the uniform: zeros when off, LUT after the header', () => {
    expect(noiseUniform(null).every((v) => v === 0)).toBe(true)
    const n = createNoise({ scale: 0.05, strength: 0.5, curve: [[0, 0], [1, 1]] })
    const u = noiseUniform(n)
    expect(u[0]).toBeCloseTo(20)
    expect(u[2]).toBe(0)
    expect(u.length).toBe(4 + NOISE_LUT_SIZE)
    expect(u[4 + NOISE_LUT_SIZE - 1]).toBeCloseTo(1)
  })
})

describe('tiles', () => {
  it('splits the vertices into full tiles, each one exactly once', () => {
    const m = divide(divide(createLevel(createQuadSphere(8), null))).mesh
    const t = buildTiles(m)
    expect(t.numTiles).toBe(Math.ceil(m.vertexCount / TILE_SIZE))
    const seen = new Uint8Array(m.vertexCount)
    for (const v of t.order) if (v !== NO_VERTEX) seen[v]++
    expect(seen.every((c) => c === 1)).toBe(true)
    // Each tile touches itself or neighbours, never nothing.
    for (let k = 0; k < t.numTiles; k++) expect(t.adjacency[k + 1] - t.adjacency[k]).toBeGreaterThan(0)
  })

  it('groups vertices that are close: far more compact than a random split', () => {
    const m = divide(divide(divide(createLevel(createQuadSphere(8), null)))).mesh
    const extent = (order: ArrayLike<number>): number => {
      const sizes: number[] = []
      for (let k = 0; k * TILE_SIZE < m.vertexCount; k++) {
        const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity]
        for (let i = k * TILE_SIZE; i < Math.min((k + 1) * TILE_SIZE, order.length); i++) {
          const v = order[i]
          if (v === NO_VERTEX) continue
          for (let c = 0; c < 3; c++) {
            lo[c] = Math.min(lo[c], m.positions[v * 4 + c])
            hi[c] = Math.max(hi[c], m.positions[v * 4 + c])
          }
        }
        sizes.push(Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]))
      }
      return sizes.sort((a, b) => a - b)[sizes.length >> 1]
    }
    const shuffled = Array.from({ length: m.vertexCount }, (_, i) => i)
    for (let i = shuffled.length - 1; i > 0; i--) {
      const j = Math.floor(((i * 2654435761) % 4294967296) / 4294967296 * (i + 1))
      ;[shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]]
    }
    // Median tile: about 0.74 units on this sphere; a random split spans the whole sphere (~3.4).
    // Some tiles straddle distant Morton cells (up to ~2.4): a known cost, not checked here.
    expect(extent(buildTiles(m).order)).toBeLessThan(extent(shuffled) / 3)
  })
})

describe('agent tool schemas', () => {
  it('have unique snake_case names and closed object schemas', () => {
    const names = AGENT_TOOLS.map((t) => t.name)
    expect(new Set(names).size).toBe(names.length)
    for (const t of AGENT_TOOLS) {
      expect(t.name).toMatch(/^[a-z][a-z0-9_]*$/)
      expect(t.description.length).toBeGreaterThan(20)
      expect(t.inputSchema.type).toBe('object')
      expect(t.inputSchema.additionalProperties).toBe(false)
      for (const r of t.inputSchema.required ?? []) expect(Object.keys(t.inputSchema.properties)).toContain(r)
    }
  })
})
