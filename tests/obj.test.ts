// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

import { describe, expect, it } from 'vitest'
import { OBJ_HEADER, parseObj } from '../src/renderer/src/obj'
import { radiusRange, vertex } from './helpers'

const CUBE = (header = '') => `${header}
v -1 -1 -1
v 1 -1 -1
v 1 1 -1
v -1 1 -1
v -1 -1 1
v 1 -1 1
v 1 1 1
v -1 1 1
f 1 4 3 2
f 5 6 7 8
f 1 2 6 5
f 2 3 7 6
f 3 4 8 7
f 4 1 5 8`

describe('parseObj', () => {
  it('reads quads and keeps the coordinates of a Prassitele file', () => {
    const [o] = parseObj(CUBE(OBJ_HEADER))
    expect(o.mesh.quadCount).toBe(6)
    expect(o.mesh.vertexCount).toBe(8)
    expect(vertex(o.mesh, 0)).toEqual([-1, -1, -1])
  })

  it('normalizes other files to the unit sphere around their centre', () => {
    const shifted = CUBE().replace(/^v (\S+) (\S+) (\S+)$/gm, (_, x, y, z) => `v ${+x * 10 + 5} ${+y * 10} ${+z * 10 - 3}`)
    const [o] = parseObj(shifted)
    const [lo, hi] = radiusRange(o.mesh)
    expect(lo).toBeCloseTo(1, 6)
    expect(hi).toBeCloseTo(1, 6)
  })

  it('stores triangles as quads with d == c and fans n-gons', () => {
    const [o] = parseObj(`${OBJ_HEADER}\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0.5 1.5 0\nv 0 1 0\nf 1 2 3\nf 1 2 3 4 5`)
    // One triangle, then a pentagon as three triangles.
    expect(o.mesh.quadCount).toBe(4)
    for (let f = 0; f < 4; f++) expect(o.mesh.quads[f * 4 + 3]).toBe(o.mesh.quads[f * 4 + 2])
  })

  it('reads v/vt/vn and negative indices', () => {
    const a = parseObj(`${OBJ_HEADER}\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvn 0 0 1\nf 1/1/1 2/2/1 3/3/1 4/4/1`)[0]
    const b = parseObj(`${OBJ_HEADER}\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf -4 -3 -2 -1`)[0]
    expect(Array.from(a.mesh.quads)).toEqual([0, 1, 2, 3])
    expect(Array.from(b.mesh.quads)).toEqual([0, 1, 2, 3])
  })

  it('splits objects and keeps only the vertices each one uses', () => {
    const text = `${OBJ_HEADER}\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 5 5 5\nv 6 5 5\nv 6 6 5\no Head_Main\nf 1 2 3 4\no Eye\nf 5 6 7`
    const objects = parseObj(text)
    expect(objects.map((o) => o.name)).toEqual(['Head Main', 'Eye'])
    expect(objects[1].mesh.vertexCount).toBe(3)
    expect(Array.from(objects[1].mesh.quads)).toEqual([0, 1, 2, 2])
    expect(vertex(objects[1].mesh, 0)).toEqual([5, 5, 5])
  })

  it('uses groups when there are no objects, and names unnamed parts', () => {
    const text = `${OBJ_HEADER}\nv 0 0 0\nv 1 0 0\nv 1 1 0\nf 1 2 3\ng second\nf 3 2 1`
    expect(parseObj(text).map((o) => o.name)).toEqual(['Oggetto 1', 'second'])
  })

  it('refuses a file without faces', () => {
    expect(() => parseObj('v 0 0 0\nv 1 0 0')).toThrow('OBJ without faces')
  })
})
