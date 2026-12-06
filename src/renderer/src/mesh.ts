// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

/**
 * Base mesh (≤ ~2M quads) stored GPU-friendly: positions as vec4, quads as 4 indices.
 * Triangles are stored as degenerate quads (d == c) so the whole pipeline stays quad-only.
 */
export interface QuadMesh {
  positions: Float32Array // xyz + 1, per vertex
  quads: Uint32Array // a, b, c, d per face
  vertexCount: number
  quadCount: number
}

/**
 * CSR adjacency packed in one array: [offsets (N + 1)] [entries...].
 * Offsets are absolute indices into the same array, so a shader reads
 * `for k in adj[i]..adj[i + 1]: adj[k]`.
 */
export interface Adjacency {
  vertexFaces: Uint32Array
  vertexNeighbors: Uint32Array
}

const CUBE_FACES: [number[], number[], number[]][] = [
  // normal, u, v  with cross(u, v) == normal so quads wind CCW seen from outside
  [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
  [[-1, 0, 0], [0, 0, 1], [0, 1, 0]],
  [[0, 1, 0], [0, 0, 1], [1, 0, 0]],
  [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
  [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
  [[0, 0, -1], [0, 1, 0], [1, 0, 0]]
]

/** Welded, evenly spread quad sphere with 6·n² faces. */
export function createQuadSphere(n: number): QuadMesh {
  const side = 2 * n + 1
  const keyToIndex = new Map<number, number>()
  const positions: number[] = []
  const quads = new Uint32Array(6 * n * n * 4)
  let q = 0

  const vertexAt = (cx: number, cy: number, cz: number): number => {
    const key = ((cx + n) * side + (cy + n)) * side + (cz + n)
    let idx = keyToIndex.get(key)
    if (idx === undefined) {
      idx = positions.length / 4
      keyToIndex.set(key, idx)
      const x = cx / n, y = cy / n, z = cz / n
      const x2 = x * x, y2 = y * y, z2 = z * z
      positions.push(
        x * Math.sqrt(Math.max(0, 1 - y2 / 2 - z2 / 2 + (y2 * z2) / 3)),
        y * Math.sqrt(Math.max(0, 1 - z2 / 2 - x2 / 2 + (z2 * x2) / 3)),
        z * Math.sqrt(Math.max(0, 1 - x2 / 2 - y2 / 2 + (x2 * y2) / 3)),
        1
      )
    }
    return idx
  }

  for (const [nrm, u, v] of CUBE_FACES) {
    const grid = new Uint32Array((n + 1) * (n + 1))
    for (let j = 0; j <= n; j++) {
      for (let i = 0; i <= n; i++) {
        const a = 2 * i - n, b = 2 * j - n
        grid[j * (n + 1) + i] = vertexAt(
          nrm[0] * n + u[0] * a + v[0] * b,
          nrm[1] * n + u[1] * a + v[1] * b,
          nrm[2] * n + u[2] * a + v[2] * b
        )
      }
    }
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) {
        quads[q++] = grid[j * (n + 1) + i]
        quads[q++] = grid[j * (n + 1) + i + 1]
        quads[q++] = grid[(j + 1) * (n + 1) + i + 1]
        quads[q++] = grid[(j + 1) * (n + 1) + i]
      }
    }
  }

  return {
    positions: new Float32Array(positions),
    quads,
    vertexCount: positions.length / 4,
    quadCount: quads.length / 4
  }
}

/**
 * Welded, closed quad cylinder along y (radius 0.6, height 1.6: it fits the unit sphere like the
 * default sphere). Each cap is an n×n grid stretched onto the disk, its border shared with the side
 * rings (4n quads around, rows chosen so side quads are about square): all quads, about 8.8·n².
 */
export function createQuadCylinder(n: number): QuadMesh {
  const radius = 0.6, half = 0.8
  const around = 4 * n
  const rows = Math.max(1, Math.round((2 * half) / ((2 * Math.PI * radius) / around)))
  const positions: number[] = []
  const quads: number[] = []
  const vertex = (x: number, y: number, z: number): number => {
    positions.push(x, y, z, 1)
    return positions.length / 4 - 1
  }
  // Square [-1, 1]² → unit disk; the square's border lands on the circle.
  const disk = (i: number, j: number): [number, number] => {
    const x = (2 * i) / n - 1, z = (2 * j) / n - 1
    return [x * Math.sqrt(1 - (z * z) / 2), z * Math.sqrt(1 - (x * x) / 2)]
  }
  // Border of the cap grid walked counterclockwise in (x, z): its index along the side rings.
  const perimeter = (i: number, j: number): number =>
    j === 0 ? i : i === n ? n + j : j === n ? 2 * n + (n - i) : (3 * n + (n - j)) % around
  const border: [number, number][] = []
  for (let p = 0; p < around; p++) {
    const [i, j] = p < n ? [p, 0] : p < 2 * n ? [n, p - n] : p < 3 * n ? [3 * n - p, n] : [0, 4 * n - p]
    border.push(disk(i, j))
  }
  const ring: number[][] = []
  for (let k = 0; k <= rows; k++) {
    const y = -half + (2 * half * k) / rows
    ring.push(border.map(([x, z]) => vertex(x * radius, y, z * radius)))
  }
  for (let k = 0; k < rows; k++) {
    for (let p = 0; p < around; p++) {
      const p1 = (p + 1) % around
      quads.push(ring[k][p], ring[k + 1][p], ring[k + 1][p1], ring[k][p1])
    }
  }
  for (const top of [false, true]) {
    const y = top ? half : -half
    const rim = ring[top ? rows : 0]
    const grid: number[] = []
    for (let j = 0; j <= n; j++) {
      for (let i = 0; i <= n; i++) {
        if (i === 0 || j === 0 || i === n || j === n) grid.push(rim[perimeter(i, j)])
        else {
          const [x, z] = disk(i, j)
          grid.push(vertex(x * radius, y, z * radius))
        }
      }
    }
    const at = (i: number, j: number): number => grid[j * (n + 1) + i]
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) {
        // Counterclockwise seen from outside: +y on top, −y underneath.
        if (top) quads.push(at(i, j), at(i, j + 1), at(i + 1, j + 1), at(i + 1, j))
        else quads.push(at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1))
      }
    }
  }
  return {
    positions: new Float32Array(positions),
    quads: new Uint32Array(quads),
    vertexCount: positions.length / 4,
    quadCount: quads.length / 4
  }
}

export function packCsr(count: number, lists: (push: (v: number, entry: number) => void) => void): Uint32Array {
  const counts = new Uint32Array(count)
  lists((v) => counts[v]++)
  const out = new Uint32Array(count + 1 + counts.reduce((s, c) => s + c, 0))
  let offset = count + 1
  for (let v = 0; v < count; v++) {
    out[v] = offset
    offset += counts[v]
  }
  out[count] = offset
  const cursor = out.slice(0, count)
  lists((v, entry) => {
    out[cursor[v]++] = entry
  })
  return out
}

export function buildAdjacency(mesh: QuadMesh): Adjacency {
  const { quads, quadCount, vertexCount } = mesh

  const vertexFaces = packCsr(vertexCount, (push) => {
    for (let f = 0; f < quadCount; f++) {
      for (let c = 0; c < 4; c++) {
        if (c === 3 && quads[f * 4 + 3] === quads[f * 4 + 2]) continue
        push(quads[f * 4 + c], f)
      }
    }
  })

  // On a closed manifold every edge v→w appears exactly once as "corner → next corner".
  const vertexNeighbors = packCsr(vertexCount, (push) => {
    for (let f = 0; f < quadCount; f++) {
      for (let c = 0; c < 4; c++) {
        const v = quads[f * 4 + c], w = quads[f * 4 + ((c + 1) % 4)]
        if (v !== w) push(v, w)
      }
    }
  })

  return { vertexFaces, vertexNeighbors }
}

/** The mirror image of `mesh` across x = 0, faces flipped so they still face out. */
export function mirrorX(mesh: QuadMesh): QuadMesh {
  const positions = mesh.positions.slice(0, mesh.vertexCount * 4)
  for (let i = 0; i < positions.length; i += 4) positions[i] = -positions[i]
  const quads = new Uint32Array(mesh.quadCount * 4)
  for (let f = 0; f < quads.length; f += 4) {
    quads[f] = mesh.quads[f]
    quads[f + 1] = mesh.quads[f + 3]
    quads[f + 2] = mesh.quads[f + 2]
    quads[f + 3] = mesh.quads[f + 1]
  }
  return { positions, quads, vertexCount: mesh.vertexCount, quadCount: mesh.quadCount }
}
