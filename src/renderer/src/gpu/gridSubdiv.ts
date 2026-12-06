// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

import { gridSide, type GridTopology } from '../grids'
import { GRID_DETAIL_WGSL, GRID_STITCH_WGSL, GRID_SUBDIV_WGSL } from './gridShaders'

const MAX_GROUPS_X = 65535

/** GPU Catmull-Clark and seam stitching for the grids of one Tool (tables shared by all its levels). */
export class GridGpu {
  readonly neighbors: GPUBuffer
  readonly corners: GPUBuffer
  readonly cornerGroups: GPUBuffer
  private readonly subdivPipeline: GPUComputePipeline
  private readonly edgesPipeline: GPUComputePipeline
  private readonly cornersPipeline: GPUComputePipeline
  private readonly stitchLayout: GPUBindGroupLayout
  private readonly detailLayout: GPUBindGroupLayout
  private readonly detailPipelines: Record<'encodeDetail' | 'decodeDetail' | 'carryDown', GPUComputePipeline>
  /** Stand-ins for the writable bindings a detail kernel does not use (writable bindings may not alias). */
  private readonly spare: [GPUBuffer, GPUBuffer]

  constructor(private readonly device: GPUDevice, readonly topo: GridTopology) {
    const U = GPUBufferUsage
    const upload = (data: Uint32Array, label: string): GPUBuffer => {
      const buffer = device.createBuffer({ label, size: Math.max(16, data.byteLength), usage: U.STORAGE | U.COPY_DST })
      device.queue.writeBuffer(buffer, 0, data as GPUAllowSharedBufferSource)
      return buffer
    }
    const corners = topo.corners.slice()
    for (let i = 0; i < corners.length; i++) if (topo.boundary[corners[i]]) corners[i] |= 0x80000000
    this.neighbors = upload(topo.neighbors, 'grid neighbors')
    this.corners = upload(corners, 'grid corners')
    this.cornerGroups = upload(topo.cornerGroups, 'grid corner groups')
    const subdiv = device.createShaderModule({ label: 'grid subdiv', code: GRID_SUBDIV_WGSL })
    const stitch = device.createShaderModule({ label: 'grid stitch', code: GRID_STITCH_WGSL })
    this.subdivPipeline = device.createComputePipeline({ label: 'subdivide', layout: 'auto', compute: { module: subdiv, entryPoint: 'subdivide' } })
    const C = GPUShaderStage.COMPUTE
    this.stitchLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: C, buffer: { type: 'uniform' } },
        { binding: 1, visibility: C, buffer: { type: 'storage' } },
        { binding: 2, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: C, buffer: { type: 'read-only-storage' } }
      ]
    })
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.stitchLayout] })
    this.edgesPipeline = device.createComputePipeline({ label: 'stitchEdges', layout, compute: { module: stitch, entryPoint: 'stitchEdges' } })
    this.cornersPipeline = device.createComputePipeline({ label: 'stitchCorners', layout, compute: { module: stitch, entryPoint: 'stitchCorners' } })

    this.detailLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: C, buffer: { type: 'uniform' } },
        { binding: 1, visibility: C, buffer: { type: 'storage' } },
        { binding: 2, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: C, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: C, buffer: { type: 'storage' } },
        { binding: 5, visibility: C, buffer: { type: 'read-only-storage' } }
      ]
    })
    const detail = device.createShaderModule({ label: 'grid detail', code: GRID_DETAIL_WGSL })
    const detailLayout = device.createPipelineLayout({ bindGroupLayouts: [this.detailLayout] })
    this.detailPipelines = Object.fromEntries((['encodeDetail', 'decodeDetail', 'carryDown'] as const).map((entryPoint) =>
      [entryPoint, device.createComputePipeline({ label: entryPoint, layout: detailLayout, compute: { module: detail, entryPoint } })]
    )) as GridGpu['detailPipelines']
    this.spare = [0, 1].map(() => device.createBuffer({ label: 'spare', size: 16, usage: U.STORAGE })) as [GPUBuffer, GPUBuffer]
  }

  /** Samples (vec4: xyz + mask) of grid level gl; usable as an engine mesh. */
  createSamples(gl: number, label = `grid level ${gl}`): GPUBuffer {
    const U = GPUBufferUsage
    return this.device.createBuffer({ label, size: this.bytesAt(gl), usage: U.STORAGE | U.COPY_SRC | U.COPY_DST })
  }

  /** Detail (2 × u32: f16 t, b, n, mask) of grid level gl. */
  createDetail(gl: number): GPUBuffer {
    const U = GPUBufferUsage
    return this.device.createBuffer({ label: `grid detail ${gl}`, size: this.bytesAt(gl) / 2, usage: U.STORAGE | U.COPY_SRC | U.COPY_DST })
  }

  private runDetail(
    enc: GPUCommandEncoder, entry: keyof GridGpu['detailPipelines'], gl: number, total: number,
    b: { out?: GPUBuffer; a?: GPUBuffer; b?: GPUBuffer; detail?: GPUBuffer }, keepMask = false
  ): void {
    const S = gridSide(gl)
    const groups = Math.ceil(total / 256)
    const x = Math.min(groups, MAX_GROUPS_X)
    const params = this.device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
    this.device.queue.writeBuffer(params, 0, new Uint32Array([S, this.topo.numGrids, x * 256, total, keepMask ? 1 : 0, (S + 1) / 2, 0, 0]))
    const pass = enc.beginComputePass()
    pass.setPipeline(this.detailPipelines[entry])
    pass.setBindGroup(0, this.device.createBindGroup({
      layout: this.detailLayout,
      entries: [params, b.out ?? this.spare[0], b.a ?? b.b!, b.b ?? b.a!, b.detail ?? this.spare[1], this.neighbors]
        .map((buffer, binding) => ({ binding, resource: { buffer } }))
    }))
    pass.dispatchWorkgroups(x, Math.ceil(groups / x))
    pass.end()
    this.transient.push(params)
  }

  /** Uniform buffers of level switches, freed by `flush` once the GPU is done with them. */
  private transient: GPUBuffer[] = []

  async flush(): Promise<void> {
    const done = this.transient.splice(0)
    await this.device.queue.onSubmittedWorkDone()
    for (const b of done) b.destroy()
  }

  /** detail(gl) = (fine − smooth) in smooth's tangent frames; smooth = subdivided coarse level. */
  encodeDetail(enc: GPUCommandEncoder, gl: number, fine: GPUBuffer, smooth: GPUBuffer, detail: GPUBuffer): void {
    this.runDetail(enc, 'encodeDetail', gl, this.bytesAt(gl) / 16, { a: fine, b: smooth, detail })
  }

  /** out(gl) = smooth + detail; the mask comes from the detail (keepMask) or from smooth. */
  decodeDetail(enc: GPUCommandEncoder, gl: number, smooth: GPUBuffer, detail: GPUBuffer, out: GPUBuffer, keepMask: boolean): void {
    this.runDetail(enc, 'decodeDetail', gl, this.bytesAt(gl) / 16, { out, b: smooth, detail }, keepMask)
  }

  /** coarse(gl − 1) += local mean of (fine − smooth) at level gl; coarse mask = fine mask. Stitched. */
  carryDown(enc: GPUCommandEncoder, gl: number, fine: GPUBuffer, smooth: GPUBuffer, coarse: GPUBuffer): void {
    this.runDetail(enc, 'carryDown', gl, this.bytesAt(gl - 1) / 16, { out: coarse, a: fine, b: smooth })
    this.encodeStitch(enc, gl - 1, coarse)
  }

  /** Bytes of the samples buffer at grid level `gl`. */
  bytesAt(gl: number): number {
    const S = gridSide(gl)
    return this.topo.numGrids * S * S * 16
  }

  private readonly paramCache = new Map<string, { buffer: GPUBuffer; groups: [number, number] }>()
  private readonly bindCache = new WeakMap<GPUBuffer, Map<string, GPUBindGroup>>()

  /** Uniform (S, grids, threads per row, total) and a 2D dispatch size for `total` threads; cached. */
  private params(S: number, total: number): { buffer: GPUBuffer; groups: [number, number] } {
    const key = `${S}:${total}`
    let p = this.paramCache.get(key)
    if (!p) {
      const groups = Math.ceil(total / 256)
      const x = Math.min(groups, MAX_GROUPS_X)
      const y = Math.ceil(groups / x)
      const buffer = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
      this.device.queue.writeBuffer(buffer, 0, new Uint32Array([S, this.topo.numGrids, x * 256, total]))
      p = { buffer, groups: [x, y] }
      this.paramCache.set(key, p)
    }
    return p
  }

  /** Bind group for `buffers` (keyed by the samples buffer and a name); cached. */
  private bind(samples: GPUBuffer, name: string, layout: GPUBindGroupLayout, buffers: GPUBuffer[]): GPUBindGroup {
    let byName = this.bindCache.get(samples)
    if (!byName) this.bindCache.set(samples, (byName = new Map()))
    let bg = byName.get(name)
    if (!bg) {
      bg = this.device.createBindGroup({ layout, entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })) })
      byName.set(name, bg)
    }
    return bg
  }

  /** Encodes grid level gl → gl + 1 from `src` into `dst` (stitched). */
  encodeSubdivide(enc: GPUCommandEncoder, gl: number, src: GPUBuffer, dst: GPUBuffer): void {
    const S = gridSide(gl), Sf = gridSide(gl + 1)
    const p = this.params(S, this.topo.numGrids * Sf * Sf)
    const pass = enc.beginComputePass()
    pass.setPipeline(this.subdivPipeline)
    pass.setBindGroup(0, this.device.createBindGroup({
      layout: this.subdivPipeline.getBindGroupLayout(0),
      entries: [p.buffer, src, dst, this.neighbors, this.corners, this.cornerGroups].map((buffer, binding) => ({ binding, resource: { buffer } }))
    })) // one-off per subdivision: not cached
    pass.dispatchWorkgroups(...p.groups)
    pass.end()
    this.encodeStitch(enc, gl + 1, dst)
  }

  /** Encodes the seam stitch of a samples buffer at grid level gl. */
  encodeStitch(enc: GPUCommandEncoder, gl: number, samples: GPUBuffer): void {
    const S = gridSide(gl)
    const pass = enc.beginComputePass()
    const run = (pipeline: GPUComputePipeline, total: number): void => {
      const p = this.params(S, total)
      pass.setPipeline(pipeline)
      pass.setBindGroup(0, this.bind(samples, `${pipeline.label}:${total}`, this.stitchLayout, [p.buffer, samples, this.neighbors, this.cornerGroups]))
      pass.dispatchWorkgroups(...p.groups)
    }
    if (S > 2) run(this.edgesPipeline, this.topo.numGrids * 4 * (S - 2))
    run(this.cornersPipeline, this.topo.vertexCount)
    pass.end()
  }

  destroy(): void {
    for (const b of [this.neighbors, this.corners, this.cornerGroups]) b.destroy()
    for (const p of this.paramCache.values()) p.buffer.destroy()
    for (const b of this.spare) b.destroy()
  }
}
