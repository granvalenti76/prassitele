// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

import { describe, expect, it } from 'vitest'
import { embedSession, extractSession } from '../src/renderer/src/session'

// The smallest valid PNG: 1×1 grey pixel (IHDR, IDAT, IEND).
const PNG = Uint8Array.from(
  Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAAAAAA6fptVAAAACklEQVR4nGNoAAAAggCBd81ytgAAAABJRU5ErkJggg==', 'base64')
)

describe('session PNG', () => {
  it('gives back the embedded recording', async () => {
    const text = JSON.stringify({ actions: Array.from({ length: 200 }, (_, i) => ({ i, brush: 'Clay Build' })) })
    const out = await embedSession(PNG, text)
    expect(Array.from(out.subarray(0, 8))).toEqual(Array.from(PNG.subarray(0, 8)))
    // IEND stays last.
    expect(Buffer.from(out.subarray(out.length - 8, out.length - 4)).toString()).toBe('IEND')
    expect(await extractSession(out)).toBe(text)
  })

  it('handles text outside ASCII', async () => {
    const text = 'zigomo → mento · è già'
    expect(await extractSession(await embedSession(PNG, text))).toBe(text)
  })

  it('returns null for a plain PNG or a file that is not a PNG', async () => {
    expect(await extractSession(PNG)).toBeNull()
    expect(await extractSession(new Uint8Array([1, 2, 3]))).toBeNull()
  })

  it('refuses to embed into something that is not a PNG', async () => {
    await expect(embedSession(new Uint8Array(20), 'x')).rejects.toThrow('not a PNG')
  })

  it('notices a corrupted chunk', async () => {
    const out = await embedSession(PNG, 'some recording')
    out[PNG.length - 12 + 10] ^= 0xff // a byte inside the session chunk's data
    await expect(extractSession(out)).rejects.toThrow('corrupted')
  })
})
