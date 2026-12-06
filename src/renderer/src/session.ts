// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

/**
 * A sculpting session file is a PNG of the finished sculpture with the recording inside it, deflated,
 * in a private ancillary chunk: Finder and Quick Look show the sculpture, image viewers ignore the
 * chunk, and loading the same file gives the recording back.
 */

/** Ancillary (p), private (r), reserved (S), safe to copy (s): the PNG spec's case bits. */
const CHUNK = 'prSs'
const SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]

const CRC_TABLE = Array.from({ length: 256 }, (_, n) => {
  let c = n
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1
  return c >>> 0
})

function crc32(bytes: Uint8Array): number {
  let c = 0xffffffff
  for (const b of bytes) c = CRC_TABLE[(c ^ b) & 0xff] ^ (c >>> 8)
  return (c ^ 0xffffffff) >>> 0
}

async function pipe(bytes: Uint8Array<ArrayBuffer>, stream: CompressionStream | DecompressionStream): Promise<Uint8Array<ArrayBuffer>> {
  return new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(stream)).arrayBuffer())
}

const isPng = (png: Uint8Array): boolean => SIGNATURE.every((b, i) => png[i] === b)

/** Inserts `text` (deflated) as a chunk right before the PNG's IEND. */
export async function embedSession(png: Uint8Array<ArrayBuffer>, text: string): Promise<Uint8Array<ArrayBuffer>> {
  if (!isPng(png)) throw new Error('not a PNG')
  const data = await pipe(new TextEncoder().encode(text), new CompressionStream('deflate'))
  const chunk = new Uint8Array(12 + data.length)
  const view = new DataView(chunk.buffer)
  view.setUint32(0, data.length)
  chunk.set(new TextEncoder().encode(CHUNK), 4)
  chunk.set(data, 8)
  view.setUint32(8 + data.length, crc32(chunk.subarray(4, 8 + data.length)))
  const iend = png.length - 12
  const out = new Uint8Array(png.length + chunk.length)
  out.set(png.subarray(0, iend))
  out.set(chunk, iend)
  out.set(png.subarray(iend), iend + chunk.length)
  return out
}

/** The text embedded by embedSession, or null when the file is not a session PNG. */
export async function extractSession(png: Uint8Array<ArrayBuffer>): Promise<string | null> {
  if (!isPng(png)) return null
  const view = new DataView(png.buffer, png.byteOffset, png.byteLength)
  for (let at = 8; at + 12 <= png.length; ) {
    const length = view.getUint32(at)
    const type = String.fromCharCode(...png.subarray(at + 4, at + 8))
    if (type === CHUNK) {
      const body = png.subarray(at + 8, at + 8 + length)
      if (crc32(png.subarray(at + 4, at + 8 + length)) !== view.getUint32(at + 8 + length)) throw new Error('session data corrupted')
      return new TextDecoder().decode(await pipe(body, new DecompressionStream('deflate')))
    }
    if (type === 'IEND') break
    at += 12 + length
  }
  return null
}
