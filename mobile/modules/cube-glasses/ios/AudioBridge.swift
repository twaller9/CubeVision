import AVFoundation
import Foundation

/// Plays the coach's voice on the glasses (a Bluetooth audio device) and forwards the glasses
/// mic to the server. No speech logic here. Mirrors the Android AudioBridge (PROTOCOL.md v2):
///  - `speech` with `audio_b64` → play (queued, or `interrupt` = flush first), reporting
///    `speech_started` / `speech_ended` for its `id`. No `audio_b64` → the web page speaks.
///  - `stop_audio` → stop and flush now (barge-in).
///  - The mic tap is independent of playback, so the user can talk over the coach.
/// Legacy (v1) servers still get on-device TTS of `say`.
/// Call everything on the main queue.
final class AudioBridge: NSObject, AVAudioPlayerDelegate {
  var sendMic: (Data) -> Void = { _ in }
  var sendJSON: ([String: Any]) -> Void = { _ in }
  /// (on, status, route) — status: on | off | no-permission | error: …
  var onMicState: (Bool, String, String) -> Void = { _, _, _ in }
  /// Legacy only: speak `say` on the phone when a v1 server sent no audio.
  var speakTextFallback = true

  private static let legacyInterrupting: Set<String> = ["welcome", "reset", "solution", "progress", "off_track", "lost"]
  private static let v2Events: Set<String> = ["settings", "speech", "stop_audio", "voice", "transcript"]

  private final class Item {
    let id: String?
    let player: AVAudioPlayer
    var started = false
    var ended = false
    init(id: String?, player: AVAudioPlayer) {
      self.id = id
      self.player = player
    }
  }

  private let synth = AVSpeechSynthesizer()
  private var current: Item?
  private var queue: [Item] = []
  private var v2Server = false
  private let engine = AVAudioEngine()
  private(set) var micOn = false
  private(set) var micRoute = "phone"
  /// nil = not set yet; true = mic mode (HFP); false = playback only (A2DP).
  private var sessionMicMode: Bool?
  private var routeObserver: NSObjectProtocol?

  /// Playback-only uses A2DP (good quality on the glasses). HFP (call audio) is only used
  /// while the glasses mic is being forwarded, like Android's SCO mode.
  private func configureSession(mic: Bool) {
    guard sessionMicMode != mic else { return }
    sessionMicMode = mic
    let session = AVAudioSession.sharedInstance()
    if mic {
      try? session.setCategory(.playAndRecord, mode: .voiceChat,
                               options: [.allowBluetooth, .allowBluetoothA2DP, .defaultToSpeaker])
    } else {
      try? session.setCategory(.playback, mode: .spokenAudio, options: [])
    }
    try? session.setActive(true)
  }

  func onConnected() { v2Server = false }

  // MARK: Playback

  func onServerEvent(_ event: [String: Any]) {
    let type = event["type"] as? String ?? ""
    if Self.v2Events.contains(type) { v2Server = true }
    switch type {
    case "speech":
      guard let b64 = event["audio_b64"] as? String, !b64.isEmpty else { return }
      enqueue(id: event["id"] as? String, b64: b64, interrupt: event["interrupt"] as? Bool ?? false)
    case "stop_audio":
      flush()
    default:
      guard !v2Server else { return }
      let interrupt = Self.legacyInterrupting.contains(type)
      if let b64 = event["audio_b64"] as? String, !b64.isEmpty {
        enqueue(id: nil, b64: b64, interrupt: interrupt)
      } else if speakTextFallback, let say = event["say"] as? String, !say.isEmpty {
        configureSession(mic: micOn)
        if interrupt { flush() }
        let utterance = AVSpeechUtterance(string: say)
        utterance.rate = 0.52
        synth.speak(utterance) // AVSpeechSynthesizer queues utterances itself
      }
    }
  }

  private func enqueue(id: String?, b64: String, interrupt: Bool) {
    configureSession(mic: micOn)
    if interrupt { flush() }
    guard let data = Data(base64Encoded: b64, options: .ignoreUnknownCharacters),
          let p = try? AVAudioPlayer(data: data)
    else {
      ended(id)
      return
    }
    p.delegate = self
    p.prepareToPlay() // decode ahead so queued sentences follow without a gap
    queue.append(Item(id: id, player: p))
    pump()
  }

  private func pump() {
    guard current == nil, !queue.isEmpty else { return }
    let item = queue.removeFirst()
    current = item
    if item.player.play() {
      item.started = true
      if let id = item.id { sendJSON(["type": "speech_started", "id": id]) }
    } else {
      finish(item)
    }
  }

  private func finish(_ item: Item) {
    release(item)
    if current === item { current = nil } else { queue.removeAll { $0 === item } }
    pump()
  }

  private func release(_ item: Item) {
    guard !item.ended else { return }
    item.ended = true
    item.player.delegate = nil
    item.player.stop()
    ended(item.id)
  }

  private func ended(_ id: String?) {
    if let id { sendJSON(["type": "speech_ended", "id": id]) }
  }

  /// Stop now and drop everything queued; every cut id gets its `speech_ended`.
  private func flush() {
    synth.stopSpeaking(at: .immediate)
    let cut = (current.map { [$0] } ?? []) + queue
    current = nil
    queue.removeAll()
    cut.forEach { release($0) }
  }

  func audioPlayerDidFinishPlaying(_ p: AVAudioPlayer, successfully flag: Bool) {
    DispatchQueue.main.async {
      guard let item = self.current, item.player === p else { return }
      self.finish(item)
    }
  }

  func audioPlayerDecodeErrorDidOccur(_ p: AVAudioPlayer, error: Error?) {
    audioPlayerDidFinishPlaying(p, successfully: false)
  }

  // MARK: Mic -> server (16 kHz mono PCM16)

  @MainActor
  func setMicForwarding(_ on: Bool) async -> String {
    if !on {
      stopMic()
      return "off"
    }
    if micOn { return "on" }
    let granted = await AVAudioApplication.requestRecordPermission()
    guard granted else {
      onMicState(false, "no-permission", "phone")
      return "no-permission"
    }
    configureSession(mic: true)

    let input = engine.inputNode
    // Apple's voice processing = echo cancellation + noise suppression, so the coach's own
    // voice on the glasses doesn't trigger barge-in.
    try? input.setVoiceProcessingEnabled(true)
    let inFormat = input.outputFormat(forBus: 0)
    guard inFormat.sampleRate > 0,
          let outFormat = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16_000, channels: 1, interleaved: true),
          let converter = AVAudioConverter(from: inFormat, to: outFormat)
    else {
      configureSession(mic: false)
      onMicState(false, "error: microphone unavailable", "phone")
      return "error: microphone unavailable"
    }

    let send = sendMic
    input.installTap(onBus: 0, bufferSize: 1600, format: inFormat) { buffer, _ in
      let ratio = outFormat.sampleRate / inFormat.sampleRate
      let capacity = AVAudioFrameCount(Double(buffer.frameLength) * ratio) + 16
      guard let out = AVAudioPCMBuffer(pcmFormat: outFormat, frameCapacity: capacity) else { return }
      var fed = false
      _ = converter.convert(to: out, error: nil) { _, status in
        if fed {
          status.pointee = .noDataNow
          return nil
        }
        fed = true
        status.pointee = .haveData
        return buffer
      }
      guard let channel = out.int16ChannelData, out.frameLength > 0 else { return }
      send(Data(bytes: channel[0], count: Int(out.frameLength) * 2))
    }
    do {
      try engine.start()
      micOn = true
      updateRoute()
      routeObserver = NotificationCenter.default.addObserver(
        forName: AVAudioSession.routeChangeNotification, object: nil, queue: .main
      ) { [weak self] _ in
        // The glasses' HFP link may come up after we started: the session follows it, we
        // just report the new route.
        MainActor.assumeIsolated { self?.updateRoute() }
      }
      sendJSON(["type": "mic", "on": true])
      onMicState(true, "on", micRoute)
      return "on"
    } catch {
      input.removeTap(onBus: 0)
      configureSession(mic: false)
      onMicState(false, "error: \(error.localizedDescription)", "phone")
      return "error: \(error.localizedDescription)"
    }
  }

  @MainActor
  private func updateRoute() {
    guard micOn else { return }
    let inputs = AVAudioSession.sharedInstance().currentRoute.inputs
    let route = inputs.contains { $0.portType == .bluetoothHFP || $0.portType == .bluetoothLE } ? "glasses" : "phone"
    if route != micRoute {
      micRoute = route
      onMicState(true, "on", route)
    }
  }

  private func stopMic() {
    guard micOn else { return }
    if let routeObserver { NotificationCenter.default.removeObserver(routeObserver) }
    routeObserver = nil
    engine.inputNode.removeTap(onBus: 0)
    engine.stop()
    micOn = false
    micRoute = "phone"
    configureSession(mic: false)
    sendJSON(["type": "mic", "on": false])
    onMicState(false, "off", "phone")
  }

  func shutdown() {
    stopMic()
    flush()
    try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    sessionMicMode = nil
  }
}
