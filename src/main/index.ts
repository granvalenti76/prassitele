// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

import { app, BrowserWindow, dialog, ipcMain, Menu } from 'electron'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { basename, join } from 'node:path'
import { AGENT_PORT, agentUrls, bindAgentResults, startAgentServer, stopAgentServer } from './agentServer'

// WebGPU is on by default on macOS in recent Chromium; the switch keeps older builds working.
app.commandLine.appendSwitch('enable-unsafe-webgpu')

// Unpackaged (dev / preview) the Dock shows Electron's icon: set ours. out/main → project root.
const ICON = join(__dirname, '../../resources/icon.png')

/** Sculpting sessions (PNG with the recording inside): record/ in the project, or Documents/Prassitele/record once packaged. */
const RECORD_DIR = app.isPackaged ? join(app.getPath('documents'), 'Prassitele', 'record') : join(__dirname, '../../record')

function bindSessions(): void {
  ipcMain.handle('session:save', async (_e, bytes: Uint8Array) => {
    await mkdir(RECORD_DIR, { recursive: true })
    const d = new Date()
    const pad = (n: number): string => String(n).padStart(2, '0')
    const name = `session-${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}-${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}.png`
    await writeFile(join(RECORD_DIR, name), bytes)
    return name
  })
  ipcMain.handle('session:open', async (e) => {
    await mkdir(RECORD_DIR, { recursive: true })
    const win = BrowserWindow.fromWebContents(e.sender)
    const options: Electron.OpenDialogOptions = {
      title: 'Load Sculpting Session',
      defaultPath: RECORD_DIR,
      filters: [{ name: 'Sculpting session', extensions: ['png'] }],
      properties: ['openFile']
    }
    const result = win ? await dialog.showOpenDialog(win, options) : await dialog.showOpenDialog(options)
    const path = result.filePaths[0]
    if (result.canceled || !path) return null
    return { name: basename(path), bytes: new Uint8Array(await readFile(path)) }
  })
}

/** The app's window: the Agent Server talks to its renderer. */
let mainWindow: BrowserWindow | null = null

/** Off until the user asks for it: while on, a local agent can change the sculpt. */
async function setAgentServer(on: boolean): Promise<void> {
  const win = mainWindow
  const item = Menu.getApplicationMenu()?.getMenuItemById('agent-server')
  if (!win) {
    if (item) item.checked = false
    return
  }
  if (!on) return stopAgentServer(win)
  try {
    await startAgentServer(win)
    if (item) item.checked = true
    console.log(`[agent] MCP server on ${agentUrls().join(' and ')}`)
  } catch (err) {
    if (item) item.checked = false
    dialog.showErrorBox('Agent Server', `Could not listen on port ${AGENT_PORT}: ${(err as Error).message}`)
  }
}

function buildMenu(): void {
  // No Edit > Undo: Cmd+Z / Cmd+Shift+Z must reach the renderer (sculpt undo).
  Menu.setApplicationMenu(
    Menu.buildFromTemplate([
      { role: 'appMenu' },
      {
        label: 'Edit',
        submenu: [{ role: 'cut' }, { role: 'copy' }, { role: 'paste' }, { role: 'selectAll' }]
      },
      {
        label: 'View',
        submenu: [
          {
            id: 'show-stats',
            label: 'Show Stats',
            type: 'checkbox',
            checked: true,
            click: (item) => mainWindow?.webContents.send('view:stats', item.checked)
          },
          { type: 'separator' },
          { role: 'reload' },
          { role: 'toggleDevTools' },
          { type: 'separator' },
          { role: 'togglefullscreen' }
        ]
      },
      {
        label: 'Agent',
        submenu: [{
          id: 'agent-server',
          label: 'Agent Server (MCP)',
          type: 'checkbox',
          toolTip: `Lets an LLM agent sculpt, at http://127.0.0.1:${AGENT_PORT}/mcp and, if Tailscale is up, on the Mac's Tailscale address`,
          click: (item) => void setAgentServer(item.checked)
        }]
      },
      { role: 'windowMenu' }
    ])
  )
}

function createWindow(): void {
  const win = (mainWindow = new BrowserWindow({
    width: 1680,
    height: 1050,
    minWidth: 1100,
    minHeight: 700,
    title: 'Prassitele',
    icon: ICON, // Windows / Linux; macOS takes the Dock icon
    backgroundColor: '#262626',
    // macOS: no separate title bar; the traffic lights sit in the app's own menu row (#palettes).
    ...(process.platform === 'darwin' ? { titleBarStyle: 'hiddenInset' as const, trafficLightPosition: { x: 12, y: 9 } } : {}),
    webPreferences: { sandbox: true, contextIsolation: true, preload: join(__dirname, '../preload/index.js') }
  }))

  // Surface renderer warnings/errors (WebGPU validation goes to console.warn) in the terminal.
  win.webContents.on('console-message', (e) => {
    if (e.level === 'warning' || e.level === 'error') console.log(`[renderer ${e.level}] ${e.message}`)
  })

  if (process.env['ELECTRON_RENDERER_URL']) {
    void win.loadURL(process.env['ELECTRON_RENDERER_URL'])
  } else {
    void win.loadFile(join(__dirname, '../renderer/index.html'))
  }
}

app.whenReady().then(() => {
  app.dock?.setIcon(ICON)
  buildMenu()
  bindSessions()
  bindAgentResults()
  // The renderer remembers whether the stats are shown and tells the menu at startup.
  ipcMain.on('view:statsShown', (_e, on: boolean) => {
    const item = Menu.getApplicationMenu()?.getMenuItemById('show-stats')
    if (item) item.checked = on
  })
  createWindow()
  if (process.env['PRASSITELE_AGENT'] === '1') void setAgentServer(true)
  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow()
  })
})

app.on('window-all-closed', () => app.quit())
