// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

import { describe, expect, it } from 'vitest'
import { createQuadSphere } from '../src/renderer/src/mesh'
import { buildSubdivTopology, prolongMask } from '../src/renderer/src/subdiv'
import { HIDDEN_OFFSET, isHidden, maskOf, withHidden } from '../src/renderer/src/visibility'

describe('hidden vertices in the mask channel', () => {
  it('round-trips the mask and the hidden flag', () => {
    for (const m of [0, 0.25, 1]) {
      for (const h of [false, true]) {
        const raw = withHidden(m, h)
        expect(isHidden(raw)).toBe(h)
        expect(maskOf(raw)).toBeCloseTo(m, 12)
      }
    }
    expect(withHidden(0, true)).toBe(HIDDEN_OFFSET)
  })

  it('subdivides them: points made from a hidden vertex are hidden, masks still average', () => {
    const m = createQuadSphere(3)
    const t = buildSubdivTopology(m)
    const mask = new Float32Array(m.vertexCount)
    // Hide the top cap; give the rest a mask of 0.5 on even vertices.
    for (let v = 0; v < m.vertexCount; v++) {
      const top = m.positions[v * 4 + 1] > 0.6
      mask[v] = withHidden(v % 2 ? 0 : 0.5, top)
    }
    const out = prolongMask(t, mask)
    const N = m.vertexCount, E = t.edges.length / 2
    for (let v = 0; v < N; v++) expect(out[v]).toBe(mask[v])
    for (let e = 0; e < E; e++) {
      const a = mask[t.edges[e * 2]], b = mask[t.edges[e * 2 + 1]]
      expect(isHidden(out[N + e])).toBe(isHidden(a) || isHidden(b))
      expect(maskOf(out[N + e])).toBeCloseTo((maskOf(a) + maskOf(b)) / 2, 6)
    }
    for (let f = 0; f < m.quadCount; f++) {
      const corners = Array.from(t.faceVerts.subarray(t.faceStart[f], t.faceStart[f + 1]), (v) => mask[v])
      expect(isHidden(out[N + E + f])).toBe(corners.some(isHidden))
      expect(maskOf(out[N + E + f])).toBeGreaterThanOrEqual(0)
      expect(maskOf(out[N + E + f])).toBeLessThanOrEqual(1)
    }
  })
})
