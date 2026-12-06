// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

/**
 * Hidden vertices (Cmd+Shift Rect / Lasso) are kept in the mask channel:
 * stored value = mask + HIDDEN_OFFSET. They follow the levels and the undo with the mask, read as
 * fully masked while sculpting, and the faces that touch them are not drawn. Must match HIDDEN_WGSL.
 */
export const HIDDEN_OFFSET = 2

export const isHidden = (raw: number): boolean => raw >= 1.5
export const maskOf = (raw: number): number => (raw >= 1.5 ? raw - HIDDEN_OFFSET : raw)
export const withHidden = (mask: number, hidden: boolean): number => (hidden ? mask + HIDDEN_OFFSET : mask)
