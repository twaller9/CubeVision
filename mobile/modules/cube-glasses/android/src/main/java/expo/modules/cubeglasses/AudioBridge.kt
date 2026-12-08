package expo.modules.cubeglasses

import android.annotation.SuppressLint
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioAttributes
import android.media.AudioDeviceCallback
import android.media.AudioDeviceInfo
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.MediaPlayer
import android.media.MediaRecorder
import android.media.audiofx.AcousticEchoCanceler
import android.media.audiofx.NoiseSuppressor
import android.os.Handler
import android.os.HandlerThread
import android.speech.tts.TextToSpeech
import android.util.Base64
import android.util.Log
import androidx.core.content.ContextCompat
import java.io.File
import java.util.Locale
import org.json.JSONObject

/**
 * Plays the coach's voice on the glasses (they're a Bluetooth audio device) and forwards the
 * glasses mic to the server. No speech logic here: the server decides what to say and when.
 *
 * Protocol v2 (see PROTOCOL.md):
 *  - `speech` with `audio_b64` → play the MP3 (queued, or `interrupt` = flush first), reporting
 *    `speech_started` / `speech_ended` for its `id`. Without `audio_b64` the web page plays it.
 *  - `stop_audio` → stop and flush now (barge-in).
 *  - Mic forwarding runs on its own thread, independent of playback, so the user can talk over
 *    the coach.
 * Legacy servers (no v2 events seen on this connection) still get on-device TTS of `say`.
 *
 * All playback state lives on one background HandlerThread; MediaPlayers are created there so
 * their callbacks arrive there too, and nothing blocks the main thread.
 */
class AudioBridge(
    private val context: Context,
    private val sendMic: (ByteArray) -> Unit,
    private val sendJson: (JSONObject) -> Unit,
    /** (on, status) — status: "on" | "off" | "no-permission" | "error: …"; route in [micRoute]. */
    private val onMicState: (Boolean, String) -> Unit,
) : TextToSpeech.OnInitListener {
  companion object {
    private const val TAG = "CubeGlassesAudio"
    private const val SAMPLE_RATE = 16_000
    private const val CHUNK_BYTES = 3200 // 100 ms of 16 kHz mono PCM16
    /** Legacy (v1) event types whose speech replaced anything still queued. */
    private val LEGACY_INTERRUPTING = setOf("welcome", "reset", "solution", "progress", "off_track", "lost")
    /** Seeing any of these means the server speaks protocol v2. */
    private val V2_EVENTS = setOf("settings", "speech", "stop_audio", "voice", "transcript")
  }

  /** Legacy only: speak `say` on the phone when a v1 server sent no audio. */
  @Volatile var speakTextFallback = true

  private val thread = HandlerThread("cubeglasses-audio").apply { start() }
  private val handler = Handler(thread.looper)
  private val audioManager = context.getSystemService(AudioManager::class.java)

  private val tts = TextToSpeech(context.applicationContext, this)
  @Volatile private var ttsReady = false
  @Volatile private var v2Server = false

  private val speechAttrs =
      AudioAttributes.Builder()
          .setUsage(AudioAttributes.USAGE_ASSISTANT)
          .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
          .build()

  // While the glasses mic is open the Bluetooth link is in call (SCO) mode, so speech must use
  // the voice-communication route or it plays on the phone speaker. It also lets the platform
  // echo canceller see what we play.
  private val commAttrs =
      AudioAttributes.Builder()
          .setUsage(AudioAttributes.USAGE_VOICE_COMMUNICATION)
          .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
          .build()

  private fun currentAttrs() = if (micRunning) commAttrs else speechAttrs

  override fun onInit(status: Int) {
    ttsReady = status == TextToSpeech.SUCCESS
    if (ttsReady) {
      tts.language = Locale.US
      tts.setSpeechRate(1.05f)
      tts.setAudioAttributes(currentAttrs())
    }
  }

  /** New server connection: forget what protocol the previous one spoke. */
  fun onConnected() {
    v2Server = false
  }

  // ------------------------------------------------------------------ playback (audio thread)

  private class Item(val id: String?, val file: File) {
    var player: MediaPlayer? = null
    var prepared = false
    var started = false
    var ended = false
  }

  private var current: Item? = null
  private val queue = ArrayDeque<Item>()

  /** Any thread. Handles the audio side of one server event. */
  fun onServerEvent(event: JSONObject) {
    val type = event.optString("type")
    if (type in V2_EVENTS) v2Server = true
    when (type) {
      "speech" -> {
        val b64 = event.optString("audio_b64", "")
        if (b64.isEmpty()) return // the web page is the one speaking
        val id = event.optString("id", "").ifEmpty { null }
        val interrupt = event.optBoolean("interrupt", false)
        val format = event.optString("audio_format", "mp3")
        handler.post { enqueue(id, b64, format, interrupt) }
      }
      "stop_audio" -> handler.post { flush() }
      else -> if (!v2Server) legacy(type, event)
    }
  }

  /** v1 servers: any event could carry `say` (and maybe `audio_b64`). */
  private fun legacy(type: String, event: JSONObject) {
    val audio = event.optString("audio_b64", "")
    val say = event.optString("say", "")
    val interrupt = type in LEGACY_INTERRUPTING
    if (audio.isNotEmpty()) {
      handler.post { enqueue(null, audio, event.optString("audio_format", "mp3"), interrupt) }
    } else if (say.isNotEmpty() && speakTextFallback && ttsReady) {
      handler.post {
        if (interrupt) flush()
        val mode = if (interrupt) TextToSpeech.QUEUE_FLUSH else TextToSpeech.QUEUE_ADD
        tts.speak(say, mode, null, "cv-${System.nanoTime()}")
      }
    }
  }

  private fun enqueue(id: String?, b64: String, format: String, interrupt: Boolean) {
    if (interrupt) flush()
    val item =
        try {
          val ext = format.filter { it.isLetterOrDigit() }.ifEmpty { "mp3" }
          val file = File(context.cacheDir, "say-${System.nanoTime()}.$ext")
          file.writeBytes(Base64.decode(b64, Base64.DEFAULT))
          Item(id, file)
        } catch (t: Throwable) {
          Log.w(TAG, "audio decode failed", t)
          ended(id)
          return
        }
    queue.addLast(item)
    pump()
  }

  /** Start the next item if nothing is playing, and pre-prepare the one after it (no gaps). */
  private fun pump() {
    if (current == null) {
      val next = queue.removeFirstOrNull() ?: return
      current = next
      prepare(next)
      if (next.prepared) start(next)
    }
    queue.firstOrNull()?.let { prepare(it) }
  }

  private fun prepare(item: Item) {
    if (item.player != null || item.ended) return
    try {
      val mp = MediaPlayer() // created on the audio thread → callbacks arrive here
      item.player = mp
      mp.setAudioAttributes(currentAttrs())
      mp.setDataSource(item.file.path)
      mp.setOnPreparedListener {
        item.prepared = true
        if (current === item) start(item)
      }
      mp.setOnCompletionListener { finish(item) }
      mp.setOnErrorListener { _, what, extra ->
        Log.w(TAG, "playback error $what/$extra")
        finish(item)
        true
      }
      mp.prepareAsync()
    } catch (t: Throwable) {
      Log.w(TAG, "audio prepare failed", t)
      finish(item)
    }
  }

  private fun start(item: Item) {
    if (item.started || item.ended) return
    val mp = item.player ?: return
    try {
      mp.start()
      item.started = true
      item.id?.let { sendJson(JSONObject().put("type", "speech_started").put("id", it)) }
    } catch (t: Throwable) {
      Log.w(TAG, "audio start failed", t)
      finish(item)
    }
  }

  /** The item finished, failed or was cut: release it, report `speech_ended`, move on. */
  private fun finish(item: Item) {
    release(item)
    if (current === item) current = null else queue.remove(item)
    pump()
  }

  private fun release(item: Item) {
    if (item.ended) return
    item.ended = true
    try {
      item.player?.release()
    } catch (_: Throwable) {}
    item.player = null
    item.file.delete()
    ended(item.id)
  }

  private fun ended(id: String?) {
    if (id != null) sendJson(JSONObject().put("type", "speech_ended").put("id", id))
  }

  /** Stop now and drop everything queued; every cut id gets its `speech_ended`. */
  private fun flush() {
    try {
      tts.stop()
    } catch (_: Throwable) {}
    val cut = listOfNotNull(current) + queue
    current = null
    queue.clear()
    cut.forEach { release(it) }
  }

  // ------------------------------------------------------------------ mic forwarding

  @Volatile var micRunning = false
    private set
  /** "glasses" when the Bluetooth mic is the route, "phone" otherwise. */
  @Volatile var micRoute = "phone"
    private set
  private var micThread: Thread? = null

  private val deviceCallback =
      object : AudioDeviceCallback() {
        override fun onAudioDevicesAdded(added: Array<out AudioDeviceInfo>) {
          // The glasses' SCO link often appears after we started recording: switch to it.
          if (micRunning) routeToGlasses(retries = 3)
        }

        override fun onAudioDevicesRemoved(removed: Array<out AudioDeviceInfo>) {
          if (micRunning) routeToGlasses(retries = 0)
        }
      }

  private val commListener =
      AudioManager.OnCommunicationDeviceChangedListener { device ->
        val route = if (device != null && isBluetooth(device)) "glasses" else "phone"
        if (micRunning && route != micRoute) {
          micRoute = route
          onMicState(true, "on")
        }
      }

  private fun isBluetooth(d: AudioDeviceInfo) =
      d.type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO || d.type == AudioDeviceInfo.TYPE_BLE_HEADSET

  /** Point the call audio (mic + voice playback) at the glasses if they're available. */
  private fun routeToGlasses(retries: Int) {
    val devices = audioManager.availableCommunicationDevices
    val bt =
        devices.firstOrNull { it.type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO }
            ?: devices.firstOrNull { it.type == AudioDeviceInfo.TYPE_BLE_HEADSET }
    if (bt != null) {
      if (audioManager.communicationDevice?.id != bt.id) {
        val ok = audioManager.setCommunicationDevice(bt)
        Log.i(TAG, "route mic to ${bt.productName} (${bt.type}): $ok")
      }
    } else if (retries > 0) {
      // availableCommunicationDevices can lag the device-added callback a little.
      handler.postDelayed({ if (micRunning) routeToGlasses(retries - 1) }, 700)
    }
    val now = audioManager.communicationDevice
    micRoute = if (now != null && isBluetooth(now)) "glasses" else "phone"
  }

  /** Any thread. Turns forwarding on/off; reports via [onMicState] and a `mic` message. */
  @Synchronized
  @SuppressLint("MissingPermission")
  fun setMicForwarding(on: Boolean): String {
    if (!on) {
      stopMic()
      return "off"
    }
    if (micRunning) return "on"
    if (ContextCompat.checkSelfPermission(context, android.Manifest.permission.RECORD_AUDIO) !=
        PackageManager.PERMISSION_GRANTED) {
      onMicState(false, "no-permission")
      return "no-permission"
    }
    audioManager.mode = AudioManager.MODE_IN_COMMUNICATION
    micRunning = true // before routing so the callbacks act on late devices
    routeToGlasses(retries = 5)
    audioManager.registerAudioDeviceCallback(deviceCallback, handler)
    audioManager.addOnCommunicationDeviceChangedListener({ handler.post(it) }, commListener)

    val recorder = createRecorder()
    if (recorder == null) {
      teardownRouting()
      val err = "error: microphone unavailable"
      onMicState(false, err)
      return err
    }
    if (ttsReady) tts.setAudioAttributes(commAttrs)
    micThread = Thread({ recordLoop(recorder) }, "cubeglasses-mic").apply { start() }
    sendJson(JSONObject().put("type", "mic").put("on", true))
    onMicState(true, "on")
    return "on"
  }

  @SuppressLint("MissingPermission")
  private fun createRecorder(): Recorder? {
    val minBuf =
        AudioRecord.getMinBufferSize(SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
    val record =
        try {
          AudioRecord(
              MediaRecorder.AudioSource.VOICE_COMMUNICATION,
              SAMPLE_RATE,
              AudioFormat.CHANNEL_IN_MONO,
              AudioFormat.ENCODING_PCM_16BIT,
              maxOf(minBuf, CHUNK_BYTES * 4),
          )
        } catch (t: Throwable) {
          Log.w(TAG, "AudioRecord failed", t)
          return null
        }
    if (record.state != AudioRecord.STATE_INITIALIZED) {
      record.release()
      return null
    }
    val session = record.audioSessionId
    val aec =
        if (AcousticEchoCanceler.isAvailable())
            AcousticEchoCanceler.create(session)?.also { it.enabled = true }
        else null
    val ns =
        if (NoiseSuppressor.isAvailable()) NoiseSuppressor.create(session)?.also { it.enabled = true }
        else null
    Log.i(TAG, "mic: aec=${aec != null} ns=${ns != null}")
    return Recorder(record, aec, ns)
  }

  private class Recorder(
      val record: AudioRecord,
      val aec: AcousticEchoCanceler?,
      val ns: NoiseSuppressor?,
  ) {
    fun release() {
      try {
        record.stop()
      } catch (_: Throwable) {}
      aec?.release()
      ns?.release()
      record.release()
    }
  }

  private fun recordLoop(first: Recorder) {
    var rec: Recorder? = first
    try {
      rec!!.record.startRecording()
      val buf = ByteArray(CHUNK_BYTES)
      while (micRunning) {
        val r = rec ?: break
        val n = r.record.read(buf, 0, buf.size)
        when {
          n > 0 -> sendMic(buf.copyOf(n))
          n == AudioRecord.ERROR_DEAD_OBJECT -> {
            // Audio server restarted or the route was torn down: reopen.
            Log.w(TAG, "mic: dead object, reopening")
            r.release()
            rec = null
            Thread.sleep(200)
            rec = createRecorder()?.also { it.record.startRecording() }
            if (rec == null) break
          }
          n < 0 -> Thread.sleep(20)
        }
      }
    } catch (t: Throwable) {
      Log.w(TAG, "mic loop ended", t)
    } finally {
      rec?.release()
      if (micRunning) {
        // Died on its own: report it so the UI/server know.
        handler.post { setMicForwarding(false) }
      }
    }
  }

  @Synchronized
  private fun stopMic() {
    if (!micRunning) return
    micRunning = false
    micThread?.let { if (it !== Thread.currentThread()) it.join(500) }
    micThread = null
    teardownRouting()
    if (ttsReady) tts.setAudioAttributes(speechAttrs)
    sendJson(JSONObject().put("type", "mic").put("on", false))
    onMicState(false, "off")
  }

  private fun teardownRouting() {
    micRunning = false
    try {
      audioManager.unregisterAudioDeviceCallback(deviceCallback)
      audioManager.removeOnCommunicationDeviceChangedListener(commListener)
    } catch (_: Throwable) {}
    // Releases SCO, so playback goes back to A2DP quality.
    audioManager.clearCommunicationDevice()
    audioManager.mode = AudioManager.MODE_NORMAL
    micRoute = "phone"
  }

  fun shutdown() {
    setMicForwarding(false)
    handler.post {
      flush()
      tts.shutdown()
      thread.quitSafely()
    }
  }
}
