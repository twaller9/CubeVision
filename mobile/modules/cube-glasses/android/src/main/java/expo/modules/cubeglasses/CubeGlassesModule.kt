package expo.modules.cubeglasses

import android.view.WindowManager
import androidx.activity.ComponentActivity
import expo.modules.kotlin.functions.Coroutine
import expo.modules.kotlin.functions.Queues
import expo.modules.kotlin.modules.Module
import expo.modules.kotlin.modules.ModuleDefinition
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import org.json.JSONObject

/**
 * The phone side of CubeVision: glasses camera -> server, server speech -> glasses speakers,
 * glasses mic -> server (when the web page's `mic_source` is "glasses"). JS only draws the UI.
 */
class CubeGlassesModule : Module() {
  private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)

  private val context
    get() = requireNotNull(appContext.reactContext) { "React context not ready" }.applicationContext

  private val link: ServerLink by lazy {
    ServerLink(
        onEvent = { text -> scope.launch { handleServerEvent(text) } },
        onConnection = { connected, status ->
          if (connected) {
            audio.onConnected()
            // Tell the (new) server whether the mic is streaming.
            link.sendText(JSONObject().put("type", "mic").put("on", audio.micRunning).toString())
            // A restarted server learns that we are already streaming (it is idempotent).
            if (active) link.sendText("""{"type":"start"}""")
          }
          sendEvent("onServer", mapOf("connected" to connected, "status" to status))
        },
    )
  }

  private val audio: AudioBridge by lazy {
    AudioBridge(
        context = context,
        sendMic = { pcm -> link.sendAudio(pcm) },
        sendJson = { json -> link.sendText(json.toString()) },
        onMicState = { on, status ->
          sendEvent("onMicState", mapOf("on" to on, "status" to status, "route" to audio.micRoute))
          scope.launch { updateService() }
        },
    )
  }

  @Volatile private var streaming = false

  private val glasses: GlassesController by lazy {
    GlassesController(
        context = context,
        scope = scope,
        emit = { name, body ->
          if (name == "onStream") {
            val state = body["state"] as? String
            val now = state != "STOPPED" && state != "CLOSED"
            if (now != streaming) {
              streaming = now
              scope.launch { updateService() }
            }
          }
          sendEvent(name, body)
        },
        onJpeg = { jpeg -> link.sendFrame(jpeg) },
        clockOffsetMs = { link.clockOffsetMs },
    )
  }

  /** Keep the foreground service up while anything is being captured. */
  private fun updateService() {
    if (streaming || audio.micRunning) RelayService.start(context) else RelayService.stop(context)
  }

  /** Latest `mic_source` from the server is "glasses". */
  @Volatile private var micSourceGlasses = false

  /** Latest `mic` setting from the server is "off" (muted). */
  @Volatile private var micMuted = false

  /** Should the glasses mic be forwarded (mic_source glasses and not muted)? */
  private val micWanted
    get() = micSourceGlasses && !micMuted

  /** Mic start/stop can block briefly (thread join, routing); keep it off the main thread, in order. */
  private val micControl = java.util.concurrent.Executors.newSingleThreadExecutor()

  /**
   * True between "Start" and "Release". Outside it the app holds nothing on the glasses — no
   * camera session and no Bluetooth call-audio link for the mic — so their own capture button,
   * voice assistant and music work as usual.
   */
  @Volatile private var active = false

  private fun applyMic() {
    val want = micWanted && active
    micControl.execute { audio.setMicForwarding(want) }
  }

  /** Give the glasses back: end the camera session and drop the mic link. */
  private fun release() {
    active = false
    try {
      glasses.stopStreaming()
    } catch (_: Throwable) {}
    applyMic()
  }

  /** Same as JS `CubeGlasses.startStreaming(savedFps, savedQuality)`. Main thread. */
  private fun startStreamingNow(fps: Int, quality: String): String {
    val result = glasses.startStreaming(fps, quality)
    active = result == "ok"
    applyMic()
    return result
  }

  @Volatile private var autoStarting = false

  /**
   * The server says the session is stopped (Stop or Start over on the web app, or by voice):
   * release the glasses. Never answers the server, so it can't loop.
   */
  private fun onServerStop() {
    if (!active && !streaming) return
    android.os.Handler(android.os.Looper.getMainLooper()).post {
      try {
        release()
        appContext.currentActivity?.window?.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        android.util.Log.i("CubeGlasses", "server stop -> released the glasses")
      } catch (t: Throwable) {
        android.util.Log.w("CubeGlasses", "server stop failed", t)
      }
    }
  }

  /**
   * The server says the session is started (web app's Start, or on reconnect). Start streaming
   * with the saved quality / send fps if we can and aren't already. Never answers the server,
   * so it can't loop. Main thread.
   */
  private fun onServerStart() {
    if (active || streaming || autoStarting) return
    if (!glasses.readyToStream()) {
      android.util.Log.i("CubeGlasses", "server start ignored: SDK not ready or glasses not linked")
      return
    }
    autoStarting = true
    scope.launch {
      try {
        if (!glasses.cameraGranted()) {
          sendEvent("onStatus", mapOf("status" to "Web app pressed Start: tap Start here to allow the glasses camera."))
          return@launch
        }
        if (active || streaming) return@launch
        val prefs = context.getSharedPreferences("cubeglasses", android.content.Context.MODE_PRIVATE)
        val fps = prefs.getString("sendFps", null)?.toIntOrNull()?.takeIf { it in listOf(5, 10, 15) }
            ?: GlassesController.DEFAULT_SEND_FPS
        val quality = if (prefs.getString("quality", null) == "high") "high" else "medium"
        val result = startStreamingNow(fps, quality)
        android.util.Log.i("CubeGlasses", "server start -> startStreaming($fps, $quality): $result")
        if (result == "ok") {
          sendEvent("onStatus", mapOf("status" to ""))
          appContext.currentActivity?.window?.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        }
      } catch (t: Throwable) {
        android.util.Log.w("CubeGlasses", "server start failed", t)
      } finally {
        autoStarting = false
      }
    }
  }

  /** Apply a settings object (from the server, or one we are sending to it). */
  private fun applySettings(settings: JSONObject) {
    var changed = false
    val source = settings.optString("mic_source", "")
    if (source.isNotEmpty()) {
      micSourceGlasses = source == "glasses"
      changed = true
    }
    val mic = settings.optString("mic", "")
    if (mic.isNotEmpty()) {
      micMuted = mic == "off"
      changed = true
    }
    if (changed) applyMic()
  }

  private fun activity(): ComponentActivity =
      appContext.currentActivity as? ComponentActivity
          ?: throw IllegalStateException("No foreground activity")

  private fun handleServerEvent(text: String) {
    val event =
        try {
          JSONObject(text)
        } catch (_: Exception) {
          return
        }
    audio.onServerEvent(event)
    when (event.optString("type")) {
      "settings" -> applySettings(event.optJSONObject("settings") ?: event)
      "start" -> onServerStart()
      "stop" -> onServerStop()
    }
    // Audio stays on the native side; JS only needs the text.
    event.remove("audio_b64")
    sendEvent("onServerEvent", mapOf("json" to event.toString()))
  }

  override fun definition() = ModuleDefinition {
    Name("CubeGlasses")

    Events(
        "onRegistration", "onDevices", "onStatus", "onStream", "onPreview", "onServer",
        "onServerEvent", "onMicState", "onStats")

    OnCreate {
      // Swiping the app away must not leave the glasses stuck in our session.
      RelayService.onTaskRemoved = {
        active = false
        try {
          glasses.stopStreaming()
        } catch (_: Throwable) {}
        try {
          audio.setMicForwarding(false)
        } catch (_: Throwable) {}
      }
      // Report the camera frames per second: from the glasses, sent to the server, and
      // dropped because the link still had a frame waiting.
      scope.launch {
        var last: List<Int>? = null
        while (isActive) {
          delay(1000)
          val fps = link.takeFrameCount()
          val (glassesFps, dropped) = glasses.takeStats(fps)
          val now = listOf(fps, glassesFps, dropped)
          if (now != last) {
            last = now
            sendEvent("onStats", mapOf("fps" to fps, "glassesFps" to glassesFps, "dropped" to dropped))
          }
          if (fps > 0 || glassesFps > 0) {
            android.util.Log.i("CubeGlasses", "frames/s glasses $glassesFps sent $fps dropped(link busy) $dropped clockOffset ${link.clockOffsetMs}")
          }
        }
      }
    }

    AsyncFunction("initialize") { glasses.initialize() }.runOnQueue(Queues.MAIN)

    AsyncFunction("getRegistrationState") { glasses.registrationState() }.runOnQueue(Queues.MAIN)

    AsyncFunction("startRegistration") { glasses.startRegistration(activity()) }.runOnQueue(Queues.MAIN)

    AsyncFunction("startUnregistration") { glasses.startUnregistration(activity()) }.runOnQueue(Queues.MAIN)

    AsyncFunction("requestCameraPermission") Coroutine { -> glasses.requestCameraPermission(activity()) }

    AsyncFunction("setMockGlasses") { enabled: Boolean -> glasses.setMockGlasses(enabled) }.runOnQueue(Queues.MAIN)

    AsyncFunction("startStreaming") { fps: Int, quality: String -> startStreamingNow(fps, quality) }
        .runOnQueue(Queues.MAIN)

    AsyncFunction("setSendFps") { fps: Int -> glasses.setSendFps(fps) }

    AsyncFunction("stopStreaming") { release() }.runOnQueue(Queues.MAIN)

    AsyncFunction("connect") { url: String -> link.connect(url) }

    AsyncFunction("disconnect") { link.disconnect() }

    AsyncFunction("send") { json: String ->
      // Our own settings change (e.g. the mute button) takes effect at once, not only when the
      // server echoes it back.
      try {
        val obj = JSONObject(json)
        if (obj.optString("type") == "settings") scope.launch { applySettings(obj) }
      } catch (_: Exception) {}
      link.sendText(json)
    }

    AsyncFunction("setSpeakFallback") { on: Boolean -> audio.speakTextFallback = on }

    AsyncFunction("setMicForwarding") { on: Boolean ->
      micSourceGlasses = on
      audio.setMicForwarding(micWanted && active)
    }

    AsyncFunction("getMicState") {
      mapOf("on" to audio.micRunning, "wanted" to micWanted, "route" to audio.micRoute)
    }

    AsyncFunction("setKeepScreenOn") { on: Boolean ->
      val window = appContext.currentActivity?.window ?: return@AsyncFunction
      if (on) window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
      else window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
    }.runOnQueue(Queues.MAIN)

    // Server address and access token baked into this build (see android/build.gradle); "" = none.
    Function("getDefaults") {
      mapOf("server" to BuildConfig.DEFAULT_SERVER, "token" to BuildConfig.DEFAULT_TOKEN)
    }

    Function("getPref") { key: String ->
      context.getSharedPreferences("cubeglasses", android.content.Context.MODE_PRIVATE).getString(key, null)
    }

    Function("setPref") { key: String, value: String ->
      context.getSharedPreferences("cubeglasses", android.content.Context.MODE_PRIVATE)
          .edit().putString(key, value).apply()
    }

    OnDestroy {
      RelayService.onTaskRemoved = null
      active = false
      try {
        glasses.stopStreaming()
      } catch (_: Throwable) {}
      link.shutdown()
      audio.shutdown()
      RelayService.stop(context)
      micControl.shutdown()
      scope.cancel()
    }
  }
}
