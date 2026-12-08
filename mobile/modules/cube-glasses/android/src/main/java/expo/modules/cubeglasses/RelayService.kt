package expo.modules.cubeglasses

import android.Manifest
import android.app.ActivityManager
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.net.wifi.WifiManager
import android.os.IBinder
import android.os.PowerManager
import android.util.Log
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import androidx.core.content.ContextCompat

/**
 * Foreground service that keeps the relay alive with the screen off or the app in the
 * background: the glasses link (connectedDevice) and the mic (microphone). It does no work
 * itself — it just holds the process, a partial wake lock and a Wi-Fi lock.
 */
class RelayService : Service() {
  companion object {
    private const val TAG = "CubeGlassesService"
    private const val CHANNEL = "cubevision-relay"
    private const val NOTIFICATION_ID = 4201
    @Volatile var running = false
      private set

    /** Called when the user swipes the app away, before the service stops. */
    @Volatile var onTaskRemoved: (() -> Unit)? = null

    private fun granted(ctx: Context, perm: String) =
        ContextCompat.checkSelfPermission(ctx, perm) == PackageManager.PERMISSION_GRANTED

    private fun inForeground(): Boolean {
      val info = ActivityManager.RunningAppProcessInfo()
      ActivityManager.getMyMemoryState(info)
      return info.importance <= ActivityManager.RunningAppProcessInfo.IMPORTANCE_FOREGROUND_SERVICE
    }

    /**
     * Starts (or keeps) the service. Only possible while the app is in the foreground.
     * No `running` guard: that flag is set asynchronously, so a stop() right before a start()
     * could leave us with no service while streaming (MOB-2). Both calls are idempotent.
     */
    fun start(ctx: Context) {
      if (!inForeground()) return // Android forbids starting it from the background
      if (!granted(ctx, Manifest.permission.BLUETOOTH_CONNECT) &&
          !granted(ctx, Manifest.permission.RECORD_AUDIO)) return
      try {
        ContextCompat.startForegroundService(ctx, Intent(ctx, RelayService::class.java))
      } catch (t: Throwable) {
        Log.w(TAG, "can't start foreground service", t)
      }
    }

    fun stop(ctx: Context) {
      ctx.stopService(Intent(ctx, RelayService::class.java))
    }
  }

  private var wakeLock: PowerManager.WakeLock? = null
  private var wifiLock: WifiManager.WifiLock? = null

  override fun onBind(intent: Intent?): IBinder? = null

  override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
    var types = 0
    if (granted(this, Manifest.permission.BLUETOOTH_CONNECT)) {
      types = types or ServiceInfo.FOREGROUND_SERVICE_TYPE_CONNECTED_DEVICE
    }
    if (granted(this, Manifest.permission.RECORD_AUDIO)) {
      types = types or ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE
    }
    try {
      ServiceCompat.startForeground(this, NOTIFICATION_ID, notification(), types)
      running = true
    } catch (t: Throwable) {
      Log.w(TAG, "startForeground failed", t)
      stopSelf()
      return START_NOT_STICKY
    }
    if (wakeLock == null) {
      wakeLock =
          getSystemService(PowerManager::class.java)
              .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "cubevision:relay")
              .apply {
                setReferenceCounted(false)
                acquire()
              }
    }
    if (wifiLock == null) {
      wifiLock =
          getSystemService(WifiManager::class.java)
              .createWifiLock(WifiManager.WIFI_MODE_FULL_LOW_LATENCY, "cubevision:relay")
              .apply {
                setReferenceCounted(false)
                acquire()
              }
    }
    return START_NOT_STICKY
  }

  private fun notification(): Notification {
    val nm = getSystemService(NotificationManager::class.java)
    if (nm.getNotificationChannel(CHANNEL) == null) {
      nm.createNotificationChannel(
          NotificationChannel(CHANNEL, "Glasses relay", NotificationManager.IMPORTANCE_LOW))
    }
    val open =
        packageManager.getLaunchIntentForPackage(packageName)?.let {
          PendingIntent.getActivity(this, 0, it, PendingIntent.FLAG_IMMUTABLE)
        }
    return NotificationCompat.Builder(this, CHANNEL)
        .setSmallIcon(applicationInfo.icon)
        .setContentTitle("CubeVision is relaying")
        .setContentText("Glasses camera and mic → coach")
        .setOngoing(true)
        .setSilent(true)
        .setContentIntent(open)
        .setForegroundServiceBehavior(NotificationCompat.FOREGROUND_SERVICE_IMMEDIATE)
        .build()
  }

  override fun onTaskRemoved(rootIntent: Intent?) {
    try {
      onTaskRemoved?.invoke()
    } catch (t: Throwable) {
      Log.w(TAG, "release on task removal failed", t)
    }
    stopSelf()
    super.onTaskRemoved(rootIntent)
  }

  override fun onDestroy() {
    running = false
    wakeLock?.release()
    wakeLock = null
    wifiLock?.release()
    wifiLock = null
    super.onDestroy()
  }
}
