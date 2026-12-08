package expo.modules.cubeglasses

import android.os.Handler
import android.os.Looper
import java.util.concurrent.TimeUnit
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okio.ByteString
import okio.ByteString.Companion.toByteString

/**
 * WebSocket to the CubeVision web app (/ws/device).
 *  up:   0x01 + JPEG frame, 0x02 + PCM16 mic audio, JSON text commands
 *  down: JSON events (coaching), handed to [onEvent]
 * Reconnects automatically.
 */
class ServerLink(
    private val onEvent: (String) -> Unit,
    private val onConnection: (Boolean, String) -> Unit,
) {
  companion object {
    private const val FRAME: Byte = 0x01
    private const val AUDIO: Byte = 0x02
    // Drop a camera frame if more than about one frame is still waiting to go out: a queued
    // frame only gets older, and the server always wants the newest one.
    private const val MIN_QUEUED_FRAME_BYTES = 96 * 1024L
    // Mic audio gets priority over frames (higher limit). Past it, chunks wait in a small
    // backlog that drops the *oldest* audio, so after a stall we resume close to real time.
    private const val MAX_QUEUED_AUDIO_BYTES = 384 * 1024L
    private const val MAX_AUDIO_BACKLOG_CHUNKS = 10 // ~1 s
    const val APP_VERSION = "2.2.0"
    private const val CLOCK_PING_MS = 5000L
  }

  // ---- clock sync with servers that announce caps "clock" in welcome: offset = server - phone
  @Volatile private var clockSupported = false
  @Volatile private var bestRtt = Long.MAX_VALUE
  @Volatile private var bestRttAt = 0L
  @Volatile var clockOffsetMs: Long? = null
    private set
  private val clockPing =
      object : Runnable {
        override fun run() {
          if (!connected || !clockSupported) return
          socket?.send("""{"type":"clock","t":${System.currentTimeMillis()}}""")
          main.postDelayed(this, CLOCK_PING_MS)
        }
      }

  /** Returns true if [text] was a clock message (consumed here). */
  private fun handleClock(text: String): Boolean {
    if (!text.contains("\"clock\"")) return false
    val ev =
        try {
          org.json.JSONObject(text)
        } catch (_: Exception) {
          return false
        }
    when (ev.optString("type")) {
      "welcome" -> {
        val caps = ev.optJSONArray("caps")
        var has = false
        if (caps != null) for (i in 0 until caps.length()) if (caps.optString(i) == "clock") has = true
        if (has && !clockSupported) {
          clockSupported = true
          // a quick burst for a good first estimate, then every few seconds
          for (k in 0 until 4) main.postDelayed({ if (connected) socket?.send("""{"type":"clock","t":${System.currentTimeMillis()}}""") }, 200L * k)
          main.postDelayed(clockPing, CLOCK_PING_MS)
        }
        return false // the app still wants the welcome
      }
      "clock" -> {
        val now = System.currentTimeMillis()
        val t = ev.optLong("t", 0L)
        val server = ev.optDouble("server", Double.NaN)
        if (t <= 0 || server.isNaN()) return true
        val rtt = now - t
        // keep the lowest-RTT sample; let it age out after a minute so drift is followed
        if (rtt <= bestRtt || now - bestRttAt > 60_000) {
          bestRtt = rtt
          bestRttAt = now
          clockOffsetMs = (server - (t + now) / 2.0).toLong()
        }
        return true
      }
    }
    return false
  }

  private val audioBacklog = ArrayDeque<ByteArray>()
  private val framesSent = java.util.concurrent.atomic.AtomicInteger(0)

  /** Frames actually handed to the socket since the last call (for the fps readout). */
  fun takeFrameCount(): Int = framesSent.getAndSet(0)

  private val client =
      OkHttpClient.Builder().pingInterval(15, TimeUnit.SECONDS).retryOnConnectionFailure(true).build()
  private val main = Handler(Looper.getMainLooper())
  @Volatile private var socket: WebSocket? = null
  @Volatile private var url: String? = null
  @Volatile private var wanted = false
  @Volatile var connected = false
    private set

  fun connect(newUrl: String) {
    url = newUrl
    wanted = true
    open()
  }

  fun disconnect() {
    wanted = false
    socket?.close(1000, "bye")
    socket = null
    connected = false
    onConnection(false, "Disconnected")
  }

  private fun open() {
    val target = url ?: return
    socket?.cancel()
    val request =
        try {
          Request.Builder().url(target).build()
        } catch (e: IllegalArgumentException) {
          onConnection(false, "Bad server URL")
          return
        }
    onConnection(false, "Connecting to $target…")
    socket = client.newWebSocket(request, Listener())
  }

  private inner class Listener : WebSocketListener() {
    override fun onOpen(webSocket: WebSocket, response: Response) {
      if (webSocket !== socket) return
      connected = true
      clockSupported = false
      clockOffsetMs = null
      bestRtt = Long.MAX_VALUE
      main.removeCallbacks(clockPing)
      synchronized(audioBacklog) { audioBacklog.clear() }
      webSocket.send(
          """{"type":"hello","device":"android-relay","app_version":"$APP_VERSION",""" +
              """"caps":["speech","stop_audio","settings"]}""")
      onConnection(true, "Connected")
    }

    override fun onMessage(webSocket: WebSocket, text: String) {
      if (webSocket !== socket) return
      if (!handleClock(text)) onEvent(text)
    }

    override fun onMessage(webSocket: WebSocket, bytes: ByteString) {}

    override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
      webSocket.close(1000, null)
    }

    override fun onClosed(webSocket: WebSocket, code: Int, reason: String) = dropped(webSocket, "closed")

    override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) =
        dropped(webSocket, t.message ?: "connection failed")
  }

  private fun dropped(webSocket: WebSocket, why: String) {
    if (webSocket !== socket) return
    connected = false
    onConnection(false, "Server link lost ($why) — retrying…")
    if (wanted) main.postDelayed({ if (wanted && !connected) open() }, 2000)
  }

  fun sendText(json: String): Boolean = socket?.send(json) ?: false

  fun sendFrame(jpeg: ByteArray): Boolean {
    val ok = sendBinary(FRAME, jpeg, maxOf(MIN_QUEUED_FRAME_BYTES, jpeg.size.toLong()))
    if (ok) framesSent.incrementAndGet()
    return ok
  }

  /** Mic thread. Never blocks; drops the oldest audio if the link can't keep up. */
  fun sendAudio(pcm: ByteArray) {
    synchronized(audioBacklog) {
      if (!connected) {
        audioBacklog.clear() // stale speech is useless once we reconnect
        return
      }
      audioBacklog.addLast(pcm)
      while (audioBacklog.size > MAX_AUDIO_BACKLOG_CHUNKS) audioBacklog.removeFirst()
      while (audioBacklog.isNotEmpty()) {
        if (!sendBinary(AUDIO, audioBacklog.first(), MAX_QUEUED_AUDIO_BYTES)) return
        audioBacklog.removeFirst()
      }
    }
  }

  private fun sendBinary(kind: Byte, payload: ByteArray, maxQueued: Long): Boolean {
    val ws = socket ?: return false
    if (!connected || ws.queueSize() > maxQueued) return false
    val data = ByteArray(payload.size + 1)
    data[0] = kind
    System.arraycopy(payload, 0, data, 1, payload.size)
    return ws.send(data.toByteString())
  }

  fun shutdown() {
    disconnect()
    client.dispatcher.executorService.shutdown()
  }
}
