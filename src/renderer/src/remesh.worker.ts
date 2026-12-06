// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

import { remesh, type RemeshSource } from './remesh'

/** Runs the remesh off the UI thread: progress messages, then the mesh (or an error). */
const scope = self as unknown as {
  onmessage: ((e: MessageEvent<{ source: RemeshSource; target: number; close?: number }>) => void) | null
  postMessage(message: unknown, transfer?: Transferable[]): void
}

scope.onmessage = (e) => {
  try {
    const { mesh, aligned } = remesh(e.data.source, e.data.target, (progress) => scope.postMessage({ progress }), e.data.close ?? 0)
    scope.postMessage({ mesh, aligned }, [mesh.positions.buffer, mesh.quads.buffer])
  } catch (err) {
    scope.postMessage({ error: (err as Error).message })
  }
}
