// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

import { defineConfig } from 'vitest/config'

// Unit tests of the code that runs without a GPU or a window: geometry, subdivision, remesh,
// file formats, agent maths. The GPU paths are checked through the agent server (see tests/README.md).
export default defineConfig({
  test: {
    include: ['tests/**/*.test.ts'],
    environment: 'node',
    testTimeout: 30_000,
    coverage: {
      provider: 'v8',
      include: ['src/renderer/src/**/*.ts', 'src/shared/**/*.ts', 'src/main/**/*.ts'],
      exclude: ['src/renderer/src/dev/**', 'src/renderer/src/env.d.ts'],
      reporter: ['text-summary', 'text', 'html'],
      reportsDirectory: 'coverage'
    }
  }
})
