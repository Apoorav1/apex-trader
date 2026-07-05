import { useState, useEffect, useRef, useCallback } from 'react'

interface WebSocketState {
  data: unknown
  connected: boolean
}

const MAX_BACKOFF_MS = 30_000
const INITIAL_BACKOFF_MS = 1_000

export function useWebSocket(channel: string): WebSocketState {
  const [data, setData] = useState<unknown>(null)
  const [connected, setConnected] = useState(false)
  const wsRef = useRef<WebSocket | null>(null)
  const reconnectTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const backoffRef = useRef(INITIAL_BACKOFF_MS)
  const mountedRef = useRef(true)

  const connect = useCallback(() => {
    if (!mountedRef.current) return

    try {
      const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
      const host = window.location.host
      const url = `${protocol}//${host}/ws/${channel}`

      const ws = new WebSocket(url)
      wsRef.current = ws

      ws.onopen = () => {
        if (!mountedRef.current) return
        setConnected(true)
        backoffRef.current = INITIAL_BACKOFF_MS
        console.log(`[WS] Connected to channel: ${channel}`)
      }

      ws.onmessage = (event) => {
        if (!mountedRef.current) return
        try {
          const parsed = JSON.parse(event.data as string)
          setData(parsed)
        } catch {
          setData(event.data)
        }
      }

      ws.onclose = (event) => {
        if (!mountedRef.current) return
        setConnected(false)
        wsRef.current = null
        console.log(`[WS] Disconnected from channel: ${channel}, code: ${event.code}`)

        // Don't reconnect on intentional close (code 1000)
        if (event.code !== 1000 && mountedRef.current) {
          const delay = Math.min(backoffRef.current, MAX_BACKOFF_MS)
          console.log(`[WS] Reconnecting in ${delay}ms...`)
          reconnectTimeoutRef.current = setTimeout(() => {
            backoffRef.current = Math.min(backoffRef.current * 2, MAX_BACKOFF_MS)
            connect()
          }, delay)
        }
      }

      ws.onerror = (error) => {
        console.error(`[WS] Error on channel: ${channel}`, error)
        ws.close()
      }
    } catch (err) {
      console.error(`[WS] Failed to connect:`, err)
      // Schedule reconnect
      if (mountedRef.current) {
        const delay = Math.min(backoffRef.current, MAX_BACKOFF_MS)
        reconnectTimeoutRef.current = setTimeout(() => {
          backoffRef.current = Math.min(backoffRef.current * 2, MAX_BACKOFF_MS)
          connect()
        }, delay)
      }
    }
  }, [channel])

  useEffect(() => {
    mountedRef.current = true
    connect()

    return () => {
      mountedRef.current = false
      if (reconnectTimeoutRef.current) {
        clearTimeout(reconnectTimeoutRef.current)
      }
      if (wsRef.current) {
        wsRef.current.close(1000, 'Component unmounted')
      }
    }
  }, [connect])

  return { data, connected }
}

export default useWebSocket
