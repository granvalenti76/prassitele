// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

/**
 * Brush alphas: grayscale height images from the project's `alpha/` folder (PSD,
 * 8/16/32 bit, raw or RLE). The image spans the square around the brush circle, its x axis along
 * the stroke; 0 = no effect, 1 = full effect.
 */
export interface AlphaImage {
  name: string
  width: number
  height: number
  /** Row-major, top row first, in [0, 1]. */
  data: Float32Array
}

// Every file dropped in alpha/ is bundled and found by its file name.
const URLS = import.meta.glob('../../../alpha/*.psd', { query: '?url', import: 'default', eager: true }) as Record<string, string>

const cache = new Map<string, Promise<AlphaImage>>()

export function loadAlpha(name: string): Promise<AlphaImage> {
  let p = cache.get(name)
  if (!p) {
    const url = Object.entries(URLS).find(([path]) => path.endsWith(`/${name}`))?.[1]
    p = url
      ? fetch(url).then((r) => r.arrayBuffer()).then((buf) => ({ name, ...parsePsd(buf) }))
      : Promise.reject(new Error(`Alpha ${name} not found in alpha/`))
    cache.set(name, p)
  }
  return p
}

/** First channel of a PSD (grayscale; for RGB the mean of the three), composite image only. */
export function parsePsd(buf: ArrayBuffer): Omit<AlphaImage, 'name'> {
  const v = new DataView(buf)
  if (v.getUint32(0) !== 0x38425053) throw new Error('Not a PSD file')
  if (v.getUint16(4) !== 1) throw new Error('PSB is not supported')
  const channels = v.getUint16(12)
  const height = v.getUint32(14)
  const width = v.getUint32(18)
  const depth = v.getUint16(22)
  const mode = v.getUint16(24)
  if (![8, 16, 32].includes(depth)) throw new Error(`${depth}-bit depth is not supported`)
  let o = 26
  for (let i = 0; i < 3; i++) o += 4 + v.getUint32(o) // color mode data, image resources, layers and masks
  const compression = v.getUint16(o)
  o += 2
  const bytesPerSample = depth / 8
  const rowBytes = width * bytesPerSample
  const planes = mode === 3 ? Math.min(3, channels) : 1
  const raw = new Uint8Array(rowBytes * height * planes)
  if (compression === 0) {
    raw.set(new Uint8Array(buf, o, raw.length))
  } else if (compression === 1) {
    // PackBits per row; the row byte counts of every channel come first.
    const counts = o
    let src = o + channels * height * 2
    for (let r = 0; r < planes * height; r++) {
      const end = src + v.getUint16(counts + r * 2)
      let dst = r * rowBytes
      while (src < end) {
        const n = v.getInt8(src++)
        if (n >= 0) {
          raw.set(new Uint8Array(buf, src, n + 1), dst)
          src += n + 1
          dst += n + 1
        } else if (n !== -128) {
          raw.fill(v.getUint8(src++), dst, dst + 1 - n)
          dst += 1 - n
        }
      }
    }
  } else {
    throw new Error('ZIP-compressed PSD is not supported')
  }
  const rv = new DataView(raw.buffer)
  const sample = (i: number): number =>
    depth === 8 ? raw[i] / 255 : depth === 16 ? rv.getUint16(i * 2) / 65535 : rv.getFloat32(i * 4)
  const n = width * height
  const data = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    let s = 0
    for (let c = 0; c < planes; c++) s += sample(c * n + i)
    data[i] = Math.min(1, Math.max(0, s / planes))
  }
  return { width, height, data }
}
