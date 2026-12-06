// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

import { contextBridge, ipcRenderer } from 'electron'
import type { AgentResult } from '../shared/agentTools'

/** What the renderer may ask of the host: sculpting session files in the record folder. */
export interface HostBridge {
  /** Writes a session PNG into the record folder; resolves with its file name. */
  saveSession(bytes: Uint8Array<ArrayBuffer>): Promise<string>
  /** Open panel on the record folder; null when cancelled. */
  openSession(): Promise<{ name: string; bytes: Uint8Array<ArrayBuffer> } | null>
  /** Registers the function that runs the tools called by an LLM agent. */
  onAgentCall(run: (name: string, args: unknown) => Promise<AgentResult>): void
  /** Called now and whenever the Agent Server is turned on or off. */
  onAgentServer(changed: (on: boolean) => void): void
  /** View > Show Stats: called when the user toggles it in the menu. */
  onShowStats(changed: (on: boolean) => void): void
  /** Keeps the menu checkbox in step with the stats shown in the viewport. */
  statsShown(on: boolean): void
}

const bridge: HostBridge = {
  saveSession: (bytes) => ipcRenderer.invoke('session:save', bytes),
  openSession: () => ipcRenderer.invoke('session:open'),
  onAgentCall: (run) => {
    ipcRenderer.on('agent:call', (_e, { id, name, args }: { id: number; name: string; args: unknown }) => {
      void run(name, args).then((result) => ipcRenderer.send('agent:result', { id, result }))
    })
  },
  onAgentServer: (changed) => {
    ipcRenderer.on('agent:server', (_e, on: boolean) => changed(on))
    void ipcRenderer.invoke('agent:serverOn').then(changed)
  },
  onShowStats: (changed) => {
    ipcRenderer.on('view:stats', (_e, on: boolean) => changed(on))
  },
  statsShown: (on) => ipcRenderer.send('view:statsShown', on)
}

contextBridge.exposeInMainWorld('host', bridge)
