// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Luca T

import { BrowserWindow, ipcMain } from 'electron'
import { createServer, type IncomingMessage, type Server as HttpServer, type ServerResponse } from 'node:http'
import { Server } from '@modelcontextprotocol/sdk/server/index.js'
import { StreamableHTTPServerTransport } from '@modelcontextprotocol/sdk/server/streamableHttp.js'
import { CallToolRequestSchema, ListToolsRequestSchema } from '@modelcontextprotocol/sdk/types.js'
import { networkInterfaces } from 'node:os'
import { readFile, stat } from 'node:fs/promises'
import { basename, isAbsolute } from 'node:path'
import { AGENT_TOOLS, REFERENCE_MAX_BYTES, type AgentResult } from '../shared/agentTools'

/** Fixed, so an agent's MCP configuration keeps working across launches. */
export const AGENT_PORT = Number(process.env['PRASSITELE_AGENT_PORT']) || 48765

/** Tailscale hands out IPv4 addresses in 100.64.0.0/10 (CGNAT space, not used on ordinary LANs). */
function isTailscaleIPv4(ip: string): boolean {
  const [a, b] = ip.split('.').map(Number)
  return a === 100 && b >= 64 && b < 128
}

/**
 * The Mac's Tailscale address, if Tailscale is up, so an agent on another machine of the tailnet can
 * connect. No token: only devices of the tailnet reach that address. Read when the server starts.
 */
function tailscaleAddress(): string | null {
  for (const list of Object.values(networkInterfaces()))
    for (const a of list ?? []) if (a.family === 'IPv4' && !a.internal && isTailscaleIPv4(a.address)) return a.address
  return null
}

/** Where the second listener is, while the server is on. */
let remoteHost: string | null = null

/** Long enough for slow operations; a window that stopped rendering ends up here. */
const CALL_TIMEOUT_MS = 180_000

const failure = (text: string): AgentResult => ({ content: [{ type: 'text', text }], isError: true })

const pending = new Map<number, (result: AgentResult) => void>()
let nextCallId = 1

/** Runs a tool in the renderer, where the engine lives. */
function callRenderer(win: BrowserWindow, name: string, args: unknown): Promise<AgentResult> {
  if (win.isDestroyed()) return Promise.resolve(failure('The Prassitele window is closed.'))
  return new Promise((resolve) => {
    const id = nextCallId++
    const timer = setTimeout(() => {
      pending.delete(id)
      resolve(failure(`Prassitele did not answer within ${CALL_TIMEOUT_MS / 1000} s: its window may be minimized or still loading. The operation may yet be applied: call get_scene before retrying.`))
    }, CALL_TIMEOUT_MS)
    pending.set(id, (result) => {
      clearTimeout(timer)
      resolve(result)
    })
    win.webContents.send('agent:call', { id, name, args })
  })
}

function createMcpServer(win: BrowserWindow): Server {
  const server = new Server({ name: 'prassitele', version: '0.0.1' }, { capabilities: { tools: {} } })
  server.setRequestHandler(ListToolsRequestSchema, () => ({ tools: AGENT_TOOLS }))
  server.setRequestHandler(CallToolRequestSchema, async (req) => {
    const { name, arguments: args } = req.params
    if (!AGENT_TOOLS.some((t) => t.name === name)) return failure(`Unknown tool: ${name}`)
    if (name === 'set_reference' && args?.['path'] !== undefined) {
      const image = await readReferenceImage(args['path'])
      if (typeof image === 'string') return failure(image)
      const { path: _path, ...rest } = args
      return callRenderer(win, name, { ...rest, image })
    }
    return callRenderer(win, name, args ?? {})
  })
  return server
}

/** Image types set_reference accepts, by their first bytes. */
const IMAGE_SIGNATURES: { mime: string; test: (b: Buffer) => boolean }[] = [
  { mime: 'image/png', test: (b) => b.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])) },
  { mime: 'image/jpeg', test: (b) => b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff },
  { mime: 'image/webp', test: (b) => b.subarray(0, 4).toString('latin1') === 'RIFF' && b.subarray(8, 12).toString('latin1') === 'WEBP' }
]

/**
 * The renderer is sandboxed, so the main process reads the file. Only image files get through: what is
 * loaded goes back to the agent through get_reference, and this must not read any other file.
 * Returns the image as base64, or why it was refused.
 */
async function readReferenceImage(path: unknown): Promise<{ data: string; mimeType: string; name: string } | string> {
  if (typeof path !== 'string' || !isAbsolute(path)) return 'path must be an absolute path to an image file'
  let info
  try {
    info = await stat(path)
  } catch {
    return `No file at ${path}`
  }
  if (!info.isFile()) return `${path} is not a file`
  if (info.size > REFERENCE_MAX_BYTES) return `${path} is ${(info.size / 1048576).toFixed(1)} MB: the limit is ${REFERENCE_MAX_BYTES / 1048576} MB`
  const bytes = await readFile(path)
  const kind = IMAGE_SIGNATURES.find((s) => s.test(bytes))
  if (!kind) return `${path} is not a PNG, JPEG or WebP image`
  return { data: bytes.toString('base64'), mimeType: kind.mime, name: basename(path) }
}

/** A web page can reach a local port too: only local, non-browser clients get through. */
function isLocalClient(req: IncomingMessage): boolean {
  const hosts = [`127.0.0.1:${AGENT_PORT}`, `localhost:${AGENT_PORT}`]
  return hosts.includes(req.headers.host ?? '') && req.headers.origin === undefined
}

/** On the Tailscale address: any Host name (IP or MagicDNS), a peer of the tailnet, no browsers. */
function isRemoteClient(req: IncomingMessage): boolean {
  const peer = req.socket.remoteAddress?.replace(/^::ffff:/, '') ?? ''
  return isTailscaleIPv4(peer) && req.headers.origin === undefined
}

function reply(res: ServerResponse, status: number, message: string): void {
  res.writeHead(status, { 'Content-Type': 'text/plain' }).end(message)
}

/** Stateless Streamable HTTP: every POST gets its own server and transport, the state is the scene. */
async function handle(win: BrowserWindow, req: IncomingMessage, res: ServerResponse, remote: boolean): Promise<void> {
  if (!(remote ? isRemoteClient(req) : isLocalClient(req))) return reply(res, 403, 'Forbidden')
  if (req.url !== '/mcp') return reply(res, 404, 'Not found')
  if (req.method !== 'POST') return reply(res, 405, 'Method not allowed')
  const server = createMcpServer(win)
  const transport = new StreamableHTTPServerTransport({ sessionIdGenerator: undefined, enableJsonResponse: true })
  res.on('close', () => {
    void transport.close()
    void server.close()
  })
  await server.connect(transport as Parameters<Server['connect']>[0])
  await transport.handleRequest(req, res)
}

let servers: HttpServer[] = []

export function bindAgentResults(): void {
  ipcMain.on('agent:result', (_e, { id, result }: { id: number; result: AgentResult }) => {
    pending.get(id)?.(result)
    pending.delete(id)
  })
  ipcMain.handle('agent:serverOn', () => servers.length > 0)
}

function listen(win: BrowserWindow, host: string, remote: boolean): Promise<HttpServer> {
  return new Promise((resolve, reject) => {
    const server = createServer((req, res) => {
      handle(win, req, res, remote).catch((err: Error) => {
        console.error('[agent]', err)
        if (!res.headersSent) reply(res, 500, err.message)
      })
    })
    server.once('error', reject)
    server.listen(AGENT_PORT, host, () => {
      server.off('error', reject)
      resolve(server)
    })
  })
}

/** The addresses the server listens on, for messages. */
export function agentUrls(): string[] {
  const hosts = ['127.0.0.1', ...(remoteHost ? [remoteHost] : [])]
  return hosts.map((h) => `http://${h}:${AGENT_PORT}/mcp`)
}

export async function startAgentServer(win: BrowserWindow): Promise<void> {
  const started: HttpServer[] = []
  const tailscale = tailscaleAddress()
  try {
    started.push(await listen(win, '127.0.0.1', false))
    if (tailscale) started.push(await listen(win, tailscale, true))
  } catch (err) {
    for (const s of started) s.close()
    throw err
  }
  servers = started
  remoteHost = tailscale
  // An agent works while the user looks at another window: a covered window must keep rendering.
  win.webContents.setBackgroundThrottling(false)
  win.webContents.send('agent:server', true)
}

export function stopAgentServer(win: BrowserWindow): void {
  for (const s of servers) {
    s.closeAllConnections()
    s.close()
  }
  servers = []
  remoteHost = null
  if (win.isDestroyed()) return
  win.webContents.setBackgroundThrottling(true)
  win.webContents.send('agent:server', false)
}
