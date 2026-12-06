// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

/**
 * Dev-only checks for the grid pipeline (run from the devtools console or over CDP):
 *   const t = await import('/src/dev/gridTest.ts'); await t.runGridTests(__prassitele.engine.device)
 */
import type { Engine, StrokeParams } from '../gpu/engine'
import { buildGridTopology, gridSide, level1Samples } from '../grids'
import { GridGpu } from '../gpu/gridSubdiv'
import { createQuadSphere, type QuadMesh } from '../mesh'
import { parseObj } from '../obj'
import { createLevel, divide } from '../subdiv'

const OPEN_BOX = `v -1 -1 -1\nv 1 -1 -1\nv 1 1 -1\nv -1 1 -1\nv -1 -1 1\nv 1 -1 1\nv 1 1 1\nv -1 1 1
f 1 4 3 2\nf 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8`
// Square pyramid: one quad and four triangles (valence-4 apex, triangle face points).
const PYRAMID = `v -1 -1 0\nv 1 -1 0\nv 1 1 0\nv -1 1 0\nv 0 0 1.4
f 1 4 3 2\nf 1 2 5\nf 2 3 5\nf 3 4 5\nf 4 1 5`

async function readBuffer(device: GPUDevice, src: GPUBuffer, size: number): Promise<Float32Array> {
  const staging = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
  const enc = device.createCommandEncoder()
  enc.copyBufferToBuffer(src, 0, staging, 0, size)
  device.queue.submit([enc.finish()])
  await staging.mapAsync(GPUMapMode.READ)
  const out = new Float32Array(staging.getMappedRange().slice(0))
  staging.destroy()
  return out
}

/** Grid subdivision of `base` up to `level` vs the CPU explicit levels: every sample must sit on a CPU vertex and vice versa. */
export async function checkSubdivision(device: GPUDevice, base: QuadMesh, level: number): Promise<Record<string, number | string>> {
  const l1 = divide(createLevel(base, null))
  const grids = buildGridTopology(l1.topo!, l1.mesh.positions)
  let cpu = l1
  for (let l = 2; l <= level; l++) cpu = divide(cpu)

  const gpu = new GridGpu(device, grids)
  const make = (gl: number): GPUBuffer =>
    device.createBuffer({ size: gpu.bytesAt(gl), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST })
  let buf = make(0)
  device.queue.writeBuffer(buf, 0, level1Samples(grids, l1.mesh.positions) as GPUAllowSharedBufferSource)
  const t0 = performance.now()
  for (let gl = 0; gl < level - 1; gl++) {
    const next = make(gl + 1)
    const enc = device.createCommandEncoder()
    gpu.encodeSubdivide(enc, gl, buf, next)
    device.queue.submit([enc.finish()])
    buf.destroy()
    buf = next
  }
  await device.queue.onSubmittedWorkDone()
  const gpuMs = performance.now() - t0
  const S = gridSide(level - 1)
  const samples = await readBuffer(device, buf, gpu.bytesAt(level - 1))
  buf.destroy()
  gpu.destroy()

  // Spatial hash of the CPU vertices.
  const P = cpu.mesh.positions, N = cpu.mesh.vertexCount
  const cell = 0.25 / Math.sqrt(cpu.mesh.quadCount)
  const key = (x: number, y: number, z: number): string => `${Math.floor(x / cell)},${Math.floor(y / cell)},${Math.floor(z / cell)}`
  const hash = new Map<string, number[]>()
  for (let v = 0; v < N; v++) {
    const k = key(P[v * 4], P[v * 4 + 1], P[v * 4 + 2])
    const list = hash.get(k)
    if (list) list.push(v)
    else hash.set(k, [v])
  }
  const hit = new Uint8Array(N)
  let worst = 0
  const count = samples.length / 4
  for (let i = 0; i < count; i++) {
    const x = samples[i * 4], y = samples[i * 4 + 1], z = samples[i * 4 + 2]
    const cx = Math.floor(x / cell), cy = Math.floor(y / cell), cz = Math.floor(z / cell)
    let best = Infinity, bestV = -1
    for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) for (let dz = -1; dz <= 1; dz++) {
      for (const v of hash.get(`${cx + dx},${cy + dy},${cz + dz}`) ?? []) {
        const d = Math.hypot(P[v * 4] - x, P[v * 4 + 1] - y, P[v * 4 + 2] - z)
        if (d < best) { best = d; bestV = v }
      }
    }
    worst = Math.max(worst, best)
    if (bestV >= 0 && best < 1e-4) hit[bestV] = 1
  }
  const missed = hit.reduce((s, h) => s + (h ? 0 : 1), 0)
  return { level, quads: cpu.mesh.quadCount, grids: grids.numGrids, S, samples: count, maxDistance: worst, cpuVerticesMissed: missed, gpuMs: Math.round(gpuMs) }
}

/** GPU time of each subdivision step of `base` up to `level` (no CPU reference: works at 50M+). */
export async function timeSubdivision(device: GPUDevice, base: QuadMesh, level: number): Promise<string[]> {
  const l1 = divide(createLevel(base, null))
  const grids = buildGridTopology(l1.topo!, l1.mesh.positions)
  const gpu = new GridGpu(device, grids)
  const make = (gl: number): GPUBuffer => device.createBuffer({ size: gpu.bytesAt(gl), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC })
  let buf = make(0)
  device.queue.writeBuffer(buf, 0, level1Samples(grids, l1.mesh.positions) as GPUAllowSharedBufferSource)
  const out: string[] = []
  for (let gl = 0; gl < level - 1; gl++) {
    const next = make(gl + 1)
    const t0 = performance.now()
    const enc = device.createCommandEncoder()
    gpu.encodeSubdivide(enc, gl, buf, next)
    device.queue.submit([enc.finish()])
    await device.queue.onSubmittedWorkDone()
    const S = gridSide(gl + 1)
    out.push(`L${gl + 2}: ${(grids.numGrids * (S - 1) * (S - 1)).toLocaleString('en')} quad, ${(gpu.bytesAt(gl + 1) / 2 ** 20).toFixed(0)} MB, ${(performance.now() - t0).toFixed(0)} ms`)
    buf.destroy()
    buf = next
  }
  buf.destroy()
  gpu.destroy()
  return out
}

/**
 * Shows `base` subdivided to `level` as grids in the engine (not wired into the Tool list).
 * Returns the GPU objects so a test can sculpt / compare.
 */
export async function showGrid(engine: Engine, base: QuadMesh, level: number): Promise<{ key: object; gpu: GridGpu; ms: number }> {
  const device = engine.device
  const l1 = divide(createLevel(base, null))
  const grids = buildGridTopology(l1.topo!, l1.mesh.positions)
  const gpu = new GridGpu(device, grids)
  const make = (gl: number): GPUBuffer => device.createBuffer({ size: gpu.bytesAt(gl), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST })
  let buf = make(0)
  device.queue.writeBuffer(buf, 0, level1Samples(grids, l1.mesh.positions) as GPUAllowSharedBufferSource)
  const t0 = performance.now()
  for (let gl = 0; gl < level - 1; gl++) {
    const next = make(gl + 1)
    const enc = device.createCommandEncoder()
    gpu.encodeSubdivide(enc, gl, buf, next)
    device.queue.submit([enc.finish()])
    buf.destroy()
    buf = next
  }
  const key = {}
  engine.setGridMesh(key, gpu, level - 1, buf)
  await device.queue.onSubmittedWorkDone()
  buf.destroy()
  return { key, gpu, ms: performance.now() - t0 }
}

/**
 * Same scripted dabs on `base` at `level` as an explicit mesh and as grids: max difference of
 * every grid sample from its explicit vertex (matched by position before sculpting), per brush.
 */
export async function compareSculpt(engine: Engine, base: QuadMesh, level: number, brushes: Record<string, unknown>[], perFrame = 8): Promise<Record<string, string>> {
  const frames = async (n: number): Promise<void> => { for (let i = 0; i < n; i++) await new Promise((r) => requestAnimationFrame(r)) }
  let cpu = divide(createLevel(base, null))
  for (let l = 2; l <= level; l++) cpu = divide(cpu)
  const canvas = document.getElementById('gpu') as HTMLCanvasElement
  const W = canvas.width, H = canvas.height
  const stroke = async (params: Record<string, unknown>): Promise<void> => {
    const p = { sign: 1, falloff: 0, sym: true, ...params } as unknown as StrokeParams
    engine.beginStroke(p)
    for (let k = 0; k < 32 / perFrame; k++) {
      const dabs = []
      for (let j = 0; j < perFrame; j++) {
        const t = (k * perFrame + j) / 32
        dabs.push({ x: W * (0.38 + 0.2 * t), y: H * (0.42 + 0.08 * Math.sin(t * 6)), dirX: 1, dirY: 0, pressure: 1, radiusPx: 70, baseRadiusPx: 70, spacing: 0.05, time: performance.now() })
      }
      engine.addDabs(p, dabs)
      await frames(2)
    }
    await frames(3)
  }
  const out: Record<string, string> = {}
  for (const params of brushes) {
    engine.setMesh({}, { ...cpu.mesh, positions: cpu.mesh.positions.slice() }, cpu.adj, null)
    await frames(3)
    await stroke(params)
    const A = await engine.readPositions()
    await showGrid(engine, base, level)
    await frames(3)
    const B0 = await engine.readPositions()
    await stroke(params)
    const B = await engine.readPositions()
    // Match samples to vertices on the untouched positions.
    const P = cpu.mesh.positions
    const cell = 0.25 / Math.sqrt(cpu.mesh.quadCount)
    const hash = new Map<string, number[]>()
    const k3 = (x: number, y: number, z: number): string => `${Math.floor(x / cell)},${Math.floor(y / cell)},${Math.floor(z / cell)}`
    for (let v = 0; v < cpu.mesh.vertexCount; v++) {
      const k = k3(P[v * 4], P[v * 4 + 1], P[v * 4 + 2])
      ;(hash.get(k) ?? hash.set(k, []).get(k)!).push(v)
    }
    let worst = 0, moved = 0, seam = 0
    const seen = new Map<number, number>()
    for (let i = 0; i < B.length / 4; i++) {
      const x = B0[i * 4], y = B0[i * 4 + 1], z = B0[i * 4 + 2]
      let best = Infinity, bv = -1
      for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) for (let dz = -1; dz <= 1; dz++) {
        for (const v of hash.get(`${Math.floor(x / cell) + dx},${Math.floor(y / cell) + dy},${Math.floor(z / cell) + dz}`) ?? []) {
          const d = Math.hypot(P[v * 4] - x, P[v * 4 + 1] - y, P[v * 4 + 2] - z)
          if (d < best) { best = d; bv = v }
        }
      }
      const e = Math.hypot(B[i * 4] - A[bv * 4], B[i * 4 + 1] - A[bv * 4 + 1], B[i * 4 + 2] - A[bv * 4 + 2])
      worst = Math.max(worst, e)
      moved = Math.max(moved, Math.hypot(A[bv * 4] - P[bv * 4], A[bv * 4 + 1] - P[bv * 4 + 1], A[bv * 4 + 2] - P[bv * 4 + 2]))
      // Copies of one vertex must agree (seams stitched).
      const prev = seen.get(bv)
      if (prev !== undefined) seam = Math.max(seam, Math.hypot(B[i * 4] - B[prev * 4], B[i * 4 + 1] - B[prev * 4 + 1], B[i * 4 + 2] - B[prev * 4 + 2]))
      else seen.set(bv, i)
    }
    out[String(params.kind)] = `max diff ${worst.toExponential(2)} (max displacement ${moved.toExponential(2)}), seam mismatch ${seam.toExponential(2)}`
  }
  return out
}

export async function runGridTests(device: GPUDevice): Promise<Record<string, unknown>> {
  return {
    sphere: await checkSubdivision(device, createQuadSphere(13), 5),
    openBox: await checkSubdivision(device, parseObj(OPEN_BOX)[0].mesh, 5),
    pyramid: await checkSubdivision(device, parseObj(PYRAMID)[0].mesh, 5)
  }
}
