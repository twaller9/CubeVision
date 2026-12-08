import { NativeModule, requireNativeModule } from 'expo';

export type MicState = {
  on: boolean;
  /** on | off | no-permission | error: … */
  status: string;
  /** glasses (Bluetooth mic) | phone */
  route?: string;
};

/** Events the native side emits. */
export type CubeGlassesEvents = {
  /** Meta AI registration: UNAVAILABLE | AVAILABLE | REGISTERING | REGISTERED | UNREGISTERING */
  onRegistration(e: { state: string }): void;
  onDevices(e: { count: number }): void;
  onStatus(e: { status: string }): void;
  /** Camera stream state from the SDK (STARTING, STREAMING, PAUSED, STOPPED, ...) */
  onStream(e: { state: string }): void;
  /** ~1.4 fps preview of what the glasses see (base64 JPEG). */
  onPreview(e: { jpeg: string; width: number; height: number }): void;
  onServer(e: { connected: boolean; status: string }): void;
  /** A server event (PROTOCOL.md), as a JSON string, with `audio_b64` stripped. */
  onServerEvent(e: { json: string }): void;
  /** Mic forwarding started/stopped (driven by the server's `mic_source` setting). */
  onMicState(e: MicState): void;
  /** Last second: frames sent to the server, frames from the glasses (Android), frames
   *  dropped because the link still had one waiting (Android). */
  onStats(e: { fps: number; glassesFps?: number; dropped?: number }): void;
};

export type VideoQuality = 'medium' | 'high';

declare class CubeGlassesModule extends NativeModule<CubeGlassesEvents> {
  initialize(): Promise<string>;
  /** Android only: current state, for re-syncing after the app comes back to the front. */
  getRegistrationState?(): Promise<string>;
  startRegistration(): Promise<void>;
  startUnregistration(): Promise<void>;
  requestCameraPermission(): Promise<'granted' | 'denied'>;
  setMockGlasses(enabled: boolean): Promise<string>;
  startStreaming(fps: number, quality: VideoQuality): Promise<string>;
  setSendFps(fps: number): Promise<void>;
  stopStreaming(): Promise<void>;
  connect(url: string): Promise<void>;
  disconnect(): Promise<void>;
  send(json: string): Promise<boolean>;
  /** Legacy (v1 servers only): speak `say` on the phone when no audio was sent. */
  setSpeakFallback(on: boolean): Promise<void>;
  /** Returns on | off | no-permission | error: … */
  setMicForwarding(on: boolean): Promise<string>;
  getMicState(): Promise<{ on: boolean; wanted: boolean; route: string }>;
  setKeepScreenOn(on: boolean): Promise<void>;
  /** Server address and access token baked into this build ("" = none). */
  getDefaults(): { server: string; token: string };
  getPref(key: string): string | null;
  setPref(key: string, value: string): void;
}

export default requireNativeModule<CubeGlassesModule>('CubeGlasses');
