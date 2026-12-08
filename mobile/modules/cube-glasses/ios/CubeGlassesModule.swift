import ExpoModulesCore
import UIKit

/// The phone side of CubeVision on iOS: glasses camera -> web app, web app -> glasses
/// speakers, optional glasses mic -> web app. Same JS API and events as Android.
public final class CubeGlassesModule: Module {
  private let link = ServerLink()
  private let audio = AudioBridge()
  private let glasses = GlassesController()

  public func definition() -> ModuleDefinition {
    Name("CubeGlasses")

    Events(
      "onRegistration", "onDevices", "onStatus", "onStream", "onPreview", "onServer",
      "onServerEvent", "onMicState", "onStats")

    OnCreate {
      let link = self.link
      self.link.onEvent = { [weak self] text in self?.handleServerEvent(text) }
      self.link.onConnection = { [weak self] connected, status in
        guard let self else { return }
        if connected {
          self.audio.onConnected()
          self.sendJSON(["type": "mic", "on": self.audio.micOn])
        }
        self.sendEvent("onServer", ["connected": connected, "status": status])
      }
      self.audio.sendMic = { [weak link] pcm in link?.sendAudio(pcm) }
      self.audio.sendJSON = { [weak self] obj in self?.sendJSON(obj) }
      self.audio.onMicState = { [weak self] on, status, route in
        self?.sendEvent("onMicState", ["on": on, "status": status, "route": route])
      }
      // Report the camera frames per second actually sent to the server.
      DispatchQueue.main.async { // needs the main run loop; ServerLink's counter is main-queue too
        self.statsTimer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
          guard let self else { return }
          let fps = self.link.takeFrameCount()
          if fps != self.lastFps {
            self.lastFps = fps
            self.sendEvent("onStats", ["fps": fps])
          }
        }
      }
      self.glasses.emit = { [weak self] name, body in self?.sendEvent(name, body) }
      self.glasses.onJPEG = { [weak link] jpeg in link?.sendFrame(jpeg) }
    }

    AsyncFunction("initialize") { () async -> String in
      await self.glasses.initialize()
    }

    AsyncFunction("startRegistration") { () async in
      await self.glasses.startRegistration()
    }

    AsyncFunction("startUnregistration") { () async in
      await self.glasses.startUnregistration()
    }

    AsyncFunction("requestCameraPermission") { () async -> String in
      await self.glasses.requestCameraPermission()
    }

    AsyncFunction("setMockGlasses") { (enabled: Bool) async -> String in
      await self.glasses.setMockGlasses(enabled)
    }

    AsyncFunction("startStreaming") { (fps: Int, quality: String) async -> String in
      await self.glasses.startStreaming(fps: fps, quality: quality)
    }

    AsyncFunction("setSendFps") { (fps: Int) in
      self.glasses.setSendFps(fps)
    }

    AsyncFunction("stopStreaming") { () async in
      await self.glasses.stopStreaming()
    }

    AsyncFunction("connect") { (url: String) in
      self.link.connect(url)
    }

    AsyncFunction("disconnect") {
      self.link.disconnect()
    }

    AsyncFunction("send") { (json: String) -> Bool in
      self.link.sendText(json)
      return true
    }

    AsyncFunction("setSpeakFallback") { (on: Bool) in
      self.audio.speakTextFallback = on
    }.runOnQueue(.main)

    AsyncFunction("setMicForwarding") { (on: Bool) async -> String in
      let want = await MainActor.run { () -> Bool in
        self.micSourceGlasses = on
        return self.micWanted
      }
      return await self.audio.setMicForwarding(want)
    }

    AsyncFunction("getMicState") { () -> [String: Any] in
      ["on": self.audio.micOn, "wanted": self.micWanted, "route": self.audio.micRoute]
    }.runOnQueue(.main)

    AsyncFunction("setKeepScreenOn") { (on: Bool) in
      UIApplication.shared.isIdleTimerDisabled = on
    }.runOnQueue(.main)

    Function("getPref") { (key: String) -> String? in
      UserDefaults.standard.string(forKey: "cubeglasses.\(key)")
    }

    Function("setPref") { (key: String, value: String) in
      UserDefaults.standard.set(value, forKey: "cubeglasses.\(key)")
    }

    OnDestroy {
      let timer = self.statsTimer
      DispatchQueue.main.async { timer?.invalidate() }
      let glasses = self.glasses
      let audio = self.audio
      Task { @MainActor in
        glasses.stopStreaming()
        audio.shutdown()
      }
      self.link.shutdown()
    }
  }

  private var statsTimer: Timer?
  private var lastFps = -1
  /// Latest `mic_source` from the server is "glasses". (main queue)
  private var micSourceGlasses = false
  /// Latest `mic` setting from the server is "off" (muted). (main queue)
  private var micMuted = false
  /// Should the glasses mic be forwarded? (main queue)
  private var micWanted: Bool { micSourceGlasses && !micMuted }

  private func sendJSON(_ obj: [String: Any]) {
    guard let data = try? JSONSerialization.data(withJSONObject: obj),
          let json = String(data: data, encoding: .utf8) else { return }
    link.sendText(json)
  }

  /// Runs on the main queue (ServerLink delivers there).
  private func handleServerEvent(_ text: String) {
    guard let data = text.data(using: .utf8),
          var event = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
    else { return }
    audio.onServerEvent(event)
    if event["type"] as? String == "settings" {
      let settings = event["settings"] as? [String: Any] ?? event
      let source = settings["mic_source"] as? String
      let mic = settings["mic"] as? String
      if let source { micSourceGlasses = source == "glasses" }
      if let mic { micMuted = mic == "off" }
      if source != nil || mic != nil {
        let want = micWanted
        let audio = self.audio
        Task { @MainActor in _ = await audio.setMicForwarding(want) }
      }
    }
    // Audio stays on the native side; JS only needs the text.
    event.removeValue(forKey: "audio_b64")
    if let slim = try? JSONSerialization.data(withJSONObject: event),
       let json = String(data: slim, encoding: .utf8) {
      sendEvent("onServerEvent", ["json": json])
    }
  }
}
