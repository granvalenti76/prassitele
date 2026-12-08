#!/usr/bin/env node
// Bridge stdio -> HTTP for the Prassitele agent server, for MCP clients that only start local
// commands (Claude desktop chat, LM Studio...). No dependencies.
// Usage: node scripts/mcp-stdio.mjs [port | host | host:port]   (default 127.0.0.1:48765)
// From another machine of the tailnet: node scripts/mcp-stdio.mjs <the Mac's Tailscale IP or name>
// The server is stateless with JSON responses: each JSON-RPC line on stdin is one POST.
import { createInterface } from 'node:readline'

const arg = process.argv[2] ?? ''
const [h, p] = /^\d+$/.test(arg) ? ['', arg] : arg.split(':')
const host = h || '127.0.0.1'
const port = Number(p || process.env.PRASSITELE_AGENT_PORT || 48765)
const url = `http://${host}:${port}/mcp`

function write(msg) {
  process.stdout.write(JSON.stringify(msg) + '\n')
}

function fail(msg, message) {
  if (msg.id === undefined || msg.id === null) return
  write({ jsonrpc: '2.0', id: msg.id, error: { code: -32000, message } })
}

async function forward(line) {
  let msg
  try {
    msg = JSON.parse(line)
  } catch {
    return
  }
  try {
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'application/json, text/event-stream' },
      body: line
    })
    const text = await res.text()
    if (!res.ok) return fail(msg, `Prassitele answered ${res.status}: ${text}`)
    if (text.trim()) {
      const body = JSON.parse(text)
      for (const m of Array.isArray(body) ? body : [body]) write(m)
    }
  } catch (err) {
    fail(msg, `Prassitele is not reachable at ${url}: turn on Agent > Agent Server (MCP). (${err.message})`)
  }
}

const pending = new Set()
const rl = createInterface({ input: process.stdin })
rl.on('line', (line) => {
  if (!line.trim()) return
  const p = forward(line).finally(() => pending.delete(p))
  pending.add(p)
})
rl.on('close', async () => {
  await Promise.all(pending)
  process.exit(0)
})
