package expo.modules.cubeglasses

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.os.SystemClock
import androidx.core.content.ContextCompat
import android.util.Base64
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.activity.result.ActivityResultLauncher
import com.meta.wearable.dat.camera.Camera
import com.meta.wearable.dat.camera.addCamera
import com.meta.wearable.dat.camera.types.StreamConfiguration
import com.meta.wearable.dat.camera.types.VideoFrame
import com.meta.wearable.dat.camera.types.VideoQuality
import com.meta.wearable.dat.core.Wearables
import com.meta.wearable.dat.core.selectors.AutoDeviceSelector
import com.meta.wearable.dat.core.session.DeviceSession
import com.meta.wearable.dat.core.session.DeviceSessionState
import com.meta.wearable.dat.core.types.Permission
import com.meta.wearable.dat.core.types.PermissionStatus
import com.meta.wearable.dat.core.types.RegistrationError
import com.meta.wearable.dat.core.types.RegistrationState
import com.meta.wearable.dat.core.types.WearablesError
import com.meta.wearable.dat.mockdevice.MockDeviceKit
import com.meta.wearable.dat.mockdevice.api.GlassesModel
import com.meta.wearable.dat.mockdevice.api.MockDeviceKitConfig
import com.meta.wearable.dat.mockdevice.api.MockGlasses
import com.meta.wearable.dat.mockdevice.api.camera.CameraFacing
import kotlin.coroutines.resume
import com.meta.wearable.dat.camera.types.StreamState
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.conflate
import kotlinx.coroutines.flow.onEach
import kotlinx.coroutines.launch
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext

/**
 * Wraps the Meta Wearables Device Access Toolkit: registration, camera permission,
 * device session and the camera stream. Each decoded frame is JPEG-encoded and handed to
 * [onJpeg] (throttled). No cube logic lives on the phone.
 */
class GlassesController(
    private val context: Context,
    private val scope: CoroutineScope,
    private val emit: (String, Map<String, Any?>) -> Unit,
    private val onJpeg: (ByteArray) -> Boolean,
    /** server clock minus phone clock (ms), or null while unknown. */
    private val clockOffsetMs: () -> Long? = { null },
) {
  companion object {
    private const val TAG = "CubeGlasses"
    private const val PREVIEW_INTERVAL_MS = 700L
    private const val JPEG_QUALITY = 75
    const val DEFAULT_SEND_FPS = 15
  }

  private var initialized = false
  private var session: DeviceSession? = null
  private var camera: Camera? = null
  private val jobs = mutableListOf<Job>()
  private var mockGlasses: MockGlasses? = null
  @Volatile private var knownRegistered = false

  @Volatile var sendIntervalMs = 1000L / DEFAULT_SEND_FPS
  private var quality = VideoQuality.MEDIUM

  /** Change how many frames per second go to the server, live. 15 = every glasses frame. */
  fun setSendFps(fps: Int) {
    sendIntervalMs = (1000.0 / fps.coerceIn(1, 30)).toLong()
  }
  private var nextDue = 0L
  @Volatile private var lastPreview = 0L

  // Frame-path counters, read once a second by the module (onStats) and sent to the server
  // in each frame's metadata.
  private val glassesFrames = java.util.concurrent.atomic.AtomicInteger(0)
  private val linkDrops = java.util.concurrent.atomic.AtomicInteger(0)
  @Volatile var glassesFps = 0
    private set
  @Volatile var sentFps = 0
    private set
  private var seq = 0L
  private var lastW = 0
  private var lastH = 0

  /** Called once a second: (glasses fps, frames dropped because the link was busy). */
  fun takeStats(sent: Int): Pair<Int, Int> {
    glassesFps = glassesFrames.getAndSet(0)
    sentFps = sent
    return glassesFps to linkDrops.getAndSet(0)
  }

  // ------------------------------------------------------------------ setup

  /** REGISTERED as soon as either the SDK or the Meta AI app says so. */
  fun registrationState(): String {
    val state = Wearables.registrationState.value
    return if (knownRegistered && state != RegistrationState.UNREGISTERING) "REGISTERED" else state.name
  }

  private fun emitRegistration() = emit("onRegistration", mapOf("state" to registrationState()))

  fun initialize(): String {
    if (initialized) {
      emitRegistration() // the screen may have been recreated and missed the first one
      return "ok"
    }
    if (ContextCompat.checkSelfPermission(context, Manifest.permission.BLUETOOTH_CONNECT) !=
        PackageManager.PERMISSION_GRANTED) {
      return "error: Bluetooth permission is needed to talk to the glasses"
    }
    val error = Wearables.initialize(context).errorOrNull()
    if (error != null && error != WearablesError.ALREADY_INITIALIZED) {
      return "error: ${error.description}"
    }
    initialized = true
    scope.launch {
      Wearables.registrationState.collect {
        if (it == RegistrationState.REGISTERED) knownRegistered = true
        if (it == RegistrationState.UNREGISTERING) knownRegistered = false
        emitRegistration()
      }
    }
    scope.launch { Wearables.devices.collect { emit("onDevices", mapOf("count" to it.size)) } }
    scope.launch {
      Wearables.registrationErrorStream.collect {
        when (it) {
          // The SDK only reports REGISTERED once it has seen the glasses; until then a tap on
          // "Link" is answered with ALREADY_REGISTERED. That's not an error: we are linked.
          RegistrationError.ALREADY_REGISTERED -> {
            knownRegistered = true
            emitRegistration()
            status("")
          }
          RegistrationError.ALREADY_UNREGISTERED -> {
            knownRegistered = false
            emitRegistration()
            status("")
          }
          else -> status("Registration error: ${it.description}")
        }
      }
    }
    return "ok"
  }

  /** SDK initialised and glasses linked (or mock glasses on): a server `start` may start streaming. */
  fun readyToStream(): Boolean =
      initialized && (mockGlasses != null || registrationState() == "REGISTERED")

  /** Glasses camera already allowed in the Meta AI app (no UI needed to start). */
  suspend fun cameraGranted(): Boolean =
      Wearables.checkPermissionStatus(Permission.CAMERA).getOrNull() == PermissionStatus.Granted

  fun startRegistration(activity: ComponentActivity) = Wearables.startRegistration(activity)

  fun startUnregistration(activity: ComponentActivity) = Wearables.startUnregistration(activity)

  /** Asks the Meta AI app for glasses-camera access if not already granted. */
  suspend fun requestCameraPermission(activity: ComponentActivity): String {
    val current = Wearables.checkPermissionStatus(Permission.CAMERA).getOrNull()
    if (current == PermissionStatus.Granted) return "granted"
    return withContext(Dispatchers.Main) {
      suspendCancellableCoroutine { cont ->
        var launcher: ActivityResultLauncher<Permission>? = null
        launcher =
            activity.activityResultRegistry.register(
                "cubeglasses-camera-${SystemClock.elapsedRealtimeNanos()}",
                Wearables.RequestPermissionContract(),
            ) { result ->
              val status = result.getOrDefault(PermissionStatus.Denied)
              launcher?.unregister()
              if (cont.isActive) cont.resume(if (status == PermissionStatus.Granted) "granted" else "denied")
            }
        cont.invokeOnCancellation { launcher.unregister() }
        launcher.launch(Permission.CAMERA)
      }
    }
  }

  /** Mock glasses: the phone's back camera pretends to be the glasses camera. */
  fun setMockGlasses(enabled: Boolean): String {
    val kit = MockDeviceKit.getInstance(context)
    return if (enabled) {
      if (!kit.isEnabled) {
        kit.enable(MockDeviceKitConfig(initiallyRegistered = true, initialPermissionsGranted = true))
      }
      if (mockGlasses == null) {
        val glasses =
            kit.pairGlasses(GlassesModel.RAYBAN_META).getOrNull()
                ?: return "error: could not create mock glasses"
        glasses.powerOn()
        glasses.unfold()
        glasses.don()
        glasses.services.camera.setCameraFeed(CameraFacing.BACK)
        mockGlasses = glasses
      }
      "ok"
    } else {
      stopStreaming()
      mockGlasses?.let { kit.unpairDevice(it) }
      mockGlasses = null
      if (kit.isEnabled) kit.disable()
      "ok"
    }
  }

  // ------------------------------------------------------------------ streaming

  /** [videoQuality]: "medium" (504x896) or "high" (720x1280). */
  fun startStreaming(fps: Int, videoQuality: String): String {
    // A tap on "Start" always begins from a clean slate, even if an old session is stuck.
    if (session != null) stopStreaming()
    setSendFps(fps)
    quality = if (videoQuality.equals("high", ignoreCase = true)) VideoQuality.HIGH else VideoQuality.MEDIUM
    var result = "ok"
    Wearables.createSession(AutoDeviceSelector())
        .onSuccess { created ->
          session = created
          emit("onStream", mapOf("state" to "STARTING")) // lets the UI show "Stop" right away
          // UNDISPATCHED so we really subscribe before start(): errors aren't replayed.
          jobs +=
              scope.launch(start = CoroutineStart.UNDISPATCHED) {
                created.errors.collect { status("Glasses: ${it.description}") }
              }
          jobs +=
              scope.launch(start = CoroutineStart.UNDISPATCHED) {
                created.state.collect { state ->
                  status("Glasses session: ${state.name.lowercase()}")
                  when (state) {
                    DeviceSessionState.STARTED -> if (camera == null) startCamera(created)
                    // A new session starts IDLE, so STOPPED always means it ended.
                    DeviceSessionState.STOPPED -> if (session === created) cleanup()
                    else -> {}
                  }
                }
              }
          created.start()
          if (session === created && created.state.value == DeviceSessionState.IDLE) {
            // Preflight failed (glasses not connected) — start() returned without starting.
            result = "error: glasses not connected — open the Meta AI app and check they're paired and on"
            status(result.removePrefix("error: "))
            stopStreaming()
          }
        }
        .onFailure { error, _ ->
          result = "error: ${error.description}"
          status("Couldn't connect to glasses: ${error.description}")
        }
    return result
  }

  private fun startCamera(s: DeviceSession) {
    s.addCamera(
            StreamConfiguration(
                videoQuality = quality, // MEDIUM 504x896 is enough per sticker; HIGH 720x1280
                frameRate = 15,
                compressVideo = false, // decoded I420 frames we can JPEG-encode
            ),
        )
        .onSuccess { cam ->
          camera = cam
          val stream = cam.stream
          // The SDK buffers up to 30 frames (2 s) for a slow collector; conflate so we always
          // look at the newest frame and never encode a stale one.
          jobs +=
              scope.launch(Dispatchers.Default) {
                stream.videoStream
                    .onEach { glassesFrames.incrementAndGet() }
                    .conflate()
                    .collect { onFrame(it) }
              }
          jobs +=
              scope.launch(start = CoroutineStart.UNDISPATCHED) {
                // The flow replays STOPPED on subscribe, so only a STOPPED/CLOSED after the
                // stream was active means it ended (glasses folded, too hot, battery, ...).
                var active = false
                stream.state.collect { st ->
                  emit("onStream", mapOf("state" to st.name))
                  val terminal = st == StreamState.STOPPED || st == StreamState.CLOSED
                  if (!terminal) active = true
                  else if (active && camera === cam) {
                    active = false
                    status("Glasses camera stopped")
                    stopStreaming()
                  }
                }
              }
          jobs += scope.launch { stream.errorStream.collect { status("Camera: ${it.description}") } }
          stream.start().onFailure { error, _ ->
            status("Camera failed to start: ${error.description}")
            stopStreaming()
          }
        }
        .onFailure { error, _ ->
          status("Couldn't open glasses camera: ${error.description}")
          stopStreaming()
        }
  }

  private fun onFrame(frame: VideoFrame) {
    if (frame.isCompressed) return
    val now = SystemClock.elapsedRealtime()
    val wall = System.currentTimeMillis()
    // Pace by due time with half a glasses frame of slack, so 10 fps from a 15 fps source
    // really is 10 (2 of every 3 frames), not 7.5.
    val interval = sendIntervalMs
    val send = now >= nextDue - 33
    val preview = now - lastPreview >= PREVIEW_INTERVAL_MS
    if (!send && !preview) return
    if (send) nextDue = maxOf(nextDue + interval, now - interval + 1)
    if (frame.width != lastW || frame.height != lastH) {
      lastW = frame.width
      lastH = frame.height
      Log.i(TAG, "glasses frames ${frame.width}x${frame.height}, requested ${quality.name} @15 fps")
    }
    val jpeg =
        try {
          val t0 = SystemClock.elapsedRealtime()
          val off = clockOffsetMs()
          val head = meta(wall + (off ?: 0L), off != null, frame)
          val j = FrameEncoder.i420ToJpeg(frame.buffer, frame.width, frame.height, JPEG_QUALITY, head)
          lastEncodeMs = SystemClock.elapsedRealtime() - t0
          j
        } catch (t: Throwable) {
          Log.w(TAG, "frame encode failed", t)
          null
        } ?: return
    if (send) {
      if (!onJpeg(jpeg)) linkDrops.incrementAndGet()
    }
    if (preview) {
      lastPreview = now
      emit(
          "onPreview",
          mapOf(
              "jpeg" to Base64.encodeToString(jpeg, Base64.NO_WRAP),
              "width" to frame.width,
              "height" to frame.height,
          ),
      )
    }
  }

  @Volatile private var lastEncodeMs = 0L

  /**
   * Frame metadata for the server (JPEG comment "CVM1" + JSON): when the SDK handed us the
   * frame, on the server's clock if synced; the previous frame's encode time; rates.
   */
  private fun meta(t: Long, synced: Boolean, frame: VideoFrame): ByteArray {
    seq++
    val json =
        """{"app":"${ServerLink.APP_VERSION}","seq":$seq,"t":$t,"enc":$lastEncodeMs,""" +
            """"clock_synced":$synced,"glasses_fps":$glassesFps,"send_fps":$sentFps,""" +
            """"quality":"${quality.name.lowercase()}","w":${frame.width},"h":${frame.height},""" +
            """"pts_us":${frame.presentationTimeUs}}"""
    return ("CVM1" + json).toByteArray(Charsets.UTF_8)
  }

  fun stopStreaming() {
    camera?.stop()
    session?.stop()
    cleanup()
  }

  private fun cleanup() {
    val old = jobs.toList()
    jobs.clear()
    camera = null
    session = null
    emit("onStream", mapOf("state" to "STOPPED"))
    old.forEach { it.cancel() }
  }

  private fun status(text: String) {
    Log.i(TAG, text)
    emit("onStatus", mapOf("status" to text))
  }
}
