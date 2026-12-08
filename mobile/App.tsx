import { StatusBar } from 'expo-status-bar';
import { useCallback, useEffect, useRef, useState } from 'react';
import {
  type Permission,
  Image,
  Linking,
  PermissionsAndroid,
  Platform,
  Pressable,
  StatusBar as RNStatusBar,
  ScrollView,
  StyleSheet,
  Switch,
  AppState,
  Text,
  TextInput,
  View,
} from 'react-native';

import CubeGlasses, { type MicState, type VideoQuality } from './modules/cube-glasses';

// Frames sent per second. 15 = every glasses frame: the server always works on the newest
// one, so sending more only makes the frame it picks up fresher (it never builds a queue).
const FPS_OPTIONS = [5, 10, 15] as const;
const DEFAULT_FPS = 15;

/** ws://host:port/ws/device?session=x -> http://host:port/api/x/stats */
function statsUrl(wsUrl: string): string | null {
  const m = wsUrl.match(/^(wss?):\/\/([^/?#]+)[^?#]*(?:\?(?:.*&)?session=([^&#]+))?/i);
  if (!m) return null;
  const token = wsUrl.match(/[?&]token=([^&#]+)/);
  return `${m[1].toLowerCase() === 'wss' ? 'https' : 'http'}://${m[2]}/api/${m[3] ?? 'default'}/stats` +
    (token ? `?token=${token[1]}` : '');
}

/** The server URL without its access token (the token has its own field and is never shown). */
function withoutToken(url: string): string {
  return url.replace(/([?&])token=[^&#]*&?/, '$1').replace(/[?&]$/, '');
}

type ServerStats = { received_fps: number; processed_fps: number; dropped_fps: number; ms: Record<string, { p50: number | null }> };

type Settings = { voice_output?: string; mic_source?: string; level?: string; mic?: string };
type Coach = {
  phase: 'idle' | 'scanning' | 'solving' | 'solved';
  step: string;
  instruction: string;
  caption: string;
  stickers: number;
  note: string;
};
const EMPTY_COACH: Coach = { phase: 'idle', step: '', instruction: '', caption: '', stickers: 0, note: '' };

/** Public tunnel hosts: always TLS on the standard port, never `ws://host:8000`. */
const TUNNEL_HOST = /\.(trycloudflare\.com|cfargotunnel\.com|ngrok-free\.app|ngrok\.app|ngrok\.io)$/i;

/**
 * Accepts `host`, `host:8000`, `ws://host:8000`, `http://host:8000/…` and returns
 * `ws://host:8000/ws/device?session=default` (keeping any explicit path/query).
 * `wss://` / `https://` (and a bare tunnel host name) give `wss://host/ws/device?...`, no port added.
 */
function normaliseServerUrl(input: string): string | null {
  const m = input.trim().match(/^(?:(wss?|https?):\/\/)?([^/?#\s]+)(\/[^?#\s]*)?(\?[^#\s]*)?$/i);
  if (!m) return null;
  const scheme = (m[1] ?? (TUNNEL_HOST.test(m[2]) ? 'wss' : 'ws')).toLowerCase();
  const secure = scheme === 'wss' || scheme === 'https';
  let host = m[2];
  const hasPort = /^\[.*\]:\d+$/.test(host) || /^[^\[\]:]+:\d+$/.test(host);
  if (!hasPort && !secure) host += ':8000';
  const path = !m[3] || m[3] === '/' ? '/ws/device' : m[3];
  const query = m[4] && m[4].length > 1 ? m[4] : '?session=default';
  return `${secure ? 'wss' : 'ws'}://${host}${path}${query}`;
}

/** Short form for display: host:port, or wss://host for a secure address. The secure scheme is
 * kept because this text is what Connect / Reconnect reads back: without it a secure address
 * came back as ws://host:8000. */
function shortUrl(url: string): string {
  return withoutToken(url).replace(/^ws:\/\//i, '').replace(/\/ws\/device\?session=default$/, '');
}

type PermResult = 'granted' | 'denied' | 'blocked';

/** Bluetooth (glasses), mic (coach hears you) and notifications (background relay). */
async function requestAndroidPermissions(): Promise<{ bt: PermResult; mic: PermResult }> {
  if (Platform.OS !== 'android') return { bt: 'granted', mic: 'granted' };
  const P = PermissionsAndroid.PERMISSIONS;
  const wanted: Permission[] = [P.BLUETOOTH_CONNECT, P.RECORD_AUDIO];
  if (typeof Platform.Version === 'number' && Platform.Version >= 33) wanted.push(P.POST_NOTIFICATIONS);
  const r = await PermissionsAndroid.requestMultiple(wanted);
  const toResult = (v: string | undefined): PermResult =>
    v === PermissionsAndroid.RESULTS.GRANTED
      ? 'granted'
      : v === PermissionsAndroid.RESULTS.NEVER_ASK_AGAIN
        ? 'blocked'
        : 'denied';
  return { bt: toResult(r[P.BLUETOOTH_CONNECT]), mic: toResult(r[P.RECORD_AUDIO]) };
}

async function hasBluetoothPermission(): Promise<boolean> {
  if (Platform.OS !== 'android') return true;
  return PermissionsAndroid.check(PermissionsAndroid.PERMISSIONS.BLUETOOTH_CONNECT);
}

/** Defaults baked into this build: server address and access token (empty strings when none). */
function bakedDefaults(): { server: string; token: string } {
  try {
    return CubeGlasses.getDefaults();
  } catch {
    return { server: '', token: '' };
  }
}

/** The server URL to connect to at launch: the saved one, else the baked-in default; with a token. */
function launchUrl(): string | null {
  const baked = bakedDefaults();
  // A build that ships a different default server than the one last applied switches to it once
  // (so installing a new build is enough); an address typed afterwards is kept as usual.
  if (baked.server && readPref('appliedDefault') !== baked.server) {
    const url = normaliseServerUrl(baked.server);
    CubeGlasses.setPref('appliedDefault', baked.server);
    if (url) {
      const full = baked.token ? `${url}&token=${encodeURIComponent(baked.token)}` : url;
      CubeGlasses.setPref('serverUrl', full);
      if (baked.token) CubeGlasses.setPref('serverToken', baked.token);
      return full;
    }
  }
  const saved = readPref('serverUrl') ?? (baked.server ? normaliseServerUrl(baked.server) : null);
  if (!saved) return null;
  if (/[?&]token=/.test(saved)) return saved;
  const token = readPref('serverToken') || baked.token;
  return token ? `${saved}&token=${encodeURIComponent(token)}` : saved;
}

function readPref(key: string): string | null {
  try {
    return CubeGlasses.getPref(key);
  } catch {
    return null;
  }
}

export default function App() {
  const [urlInput, setUrlInput] = useState(() => shortUrl(launchUrl() ?? readPref('serverUrl') ?? bakedDefaults().server));
  const [tokenInput, setTokenInput] = useState(() => readPref('serverToken') || bakedDefaults().token);
  const [server, setServer] = useState({ connected: false, status: '' });
  const [registration, setRegistration] = useState('UNAVAILABLE');
  const [stream, setStream] = useState('STOPPED');
  const [status, setStatus] = useState('');
  const [preview, setPreview] = useState<string | null>(null);
  const [coach, setCoach] = useState<Coach>(EMPTY_COACH);
  const [settings, setSettings] = useState<Settings>({});
  const [mic, setMic] = useState<MicState>({ on: false, status: 'off' });
  const [micBlocked, setMicBlocked] = useState(false);
  const [fpsSent, setFpsSent] = useState(0);
  const [glassesFps, setGlassesFps] = useState(0);
  const [linkDrops, setLinkDrops] = useState(0);
  const [serverStats, setServerStats] = useState<ServerStats | null>(null);
  const [mock, setMock] = useState(false);
  const [sdkReady, setSdkReady] = useState(false);
  const [btBlocked, setBtBlocked] = useState(false);
  const [advanced, setAdvanced] = useState(false);
  const [quality, setQuality] = useState<VideoQuality>(() =>
    readPref('quality') === 'high' ? 'high' : 'medium',
  );
  const [fps, setFps] = useState<number>(() => {
    // 'sendFps' replaces the old 'fps' pref (5/8/10) so everyone starts on the new default.
    const v = Number(readPref('sendFps'));
    return (FPS_OPTIONS as readonly number[]).includes(v) ? v : DEFAULT_FPS;
  });
  const started = useRef(false);

  const onServerEvent = useCallback((json: string) => {
    let ev: any;
    try {
      ev = JSON.parse(json);
    } catch {
      return;
    }
    switch (ev.type) {
      case 'settings':
        setSettings((s) => ({ ...s, ...(ev.settings ?? ev) }));
        return;
      case 'speech':
        if (ev.text) setCoach((c) => ({ ...c, caption: ev.text }));
        return;
      case 'move':
        setCoach((c) => ({ ...c, phase: 'solving', instruction: ev.say ?? ev.move ?? '', note: '' }));
        return;
      case 'step':
        setCoach((c) => ({ ...c, phase: 'solving', step: ev.title ?? '' }));
        return;
      case 'solution':
        setCoach((c) => ({ ...c, phase: 'solving', stickers: 54, note: '' }));
        return;
      case 'scan_progress':
        setCoach((c) => ({ ...c, phase: 'scanning', stickers: ev.stickers_known ?? c.stickers, note: '' }));
        return;
      case 'solved':
        setCoach((c) => ({ ...c, phase: 'solved', step: '', instruction: 'Solved!', note: '' }));
        return;
      case 'lost':
        setCoach((c) => ({
          ...c,
          phase: 'scanning',
          step: '',
          instruction: '',
          stickers: 0,
          note: 'Lost track of the cube. Show it again.',
        }));
        return;
      case 'reset':
        setCoach(EMPTY_COACH);
        return;
    }
  }, []);

  const setupGlasses = useCallback(async (ask: boolean) => {
    if (!ask && !(await hasBluetoothPermission())) return;
    if (ask) {
      const r = await requestAndroidPermissions();
      setMicBlocked(r.mic === 'blocked');
      if (r.bt !== 'granted') {
        setBtBlocked(r.bt === 'blocked');
        setStatus('Bluetooth permission is needed to talk to the glasses.');
        return;
      }
      if (r.mic === 'granted') {
        // The server may already want the glasses mic; retry now that we're allowed.
        const m = await CubeGlasses.getMicState();
        if (m.wanted && !m.on) CubeGlasses.setMicForwarding(true);
      }
    }
    const init = await CubeGlasses.initialize();
    setSdkReady(init === 'ok');
    if (init !== 'ok') setStatus(init);
  }, []);

  useEffect(() => {
    const subs = [
      CubeGlasses.addListener('onRegistration', (e) => setRegistration(e.state)),
      CubeGlasses.addListener('onStatus', (e) => setStatus(e.status)),
      CubeGlasses.addListener('onStream', (e) => {
        setStream(e.state);
        if (e.state === 'STOPPED' || e.state === 'CLOSED') setPreview(null);
      }),
      CubeGlasses.addListener('onPreview', (e) => setPreview(`data:image/jpeg;base64,${e.jpeg}`)),
      CubeGlasses.addListener('onServer', (e) => {
        setServer(e);
        if (!e.connected) setCoach(EMPTY_COACH); // don't keep showing a stale line from the last session
      }),
      CubeGlasses.addListener('onServerEvent', (e) => onServerEvent(e.json)),
      CubeGlasses.addListener('onMicState', (e) => setMic(e)),
      CubeGlasses.addListener('onStats', (e) => {
        setFpsSent(e.fps);
        setGlassesFps(e.glassesFps ?? 0);
        setLinkDrops(e.dropped ?? 0);
      }),
    ];
    if (!started.current) {
      started.current = true;
      const saved = launchUrl();
      if (saved) {
        CubeGlasses.setPref('serverUrl', saved);
        CubeGlasses.connect(saved);
      }
      setupGlasses(false);
    }
    // Coming back from the Meta AI app (or any other app): re-read the link state instead of
    // trusting that no event was missed while we were in the background.
    const resync = async () => {
      const state = await CubeGlasses.getRegistrationState?.().catch(() => null);
      if (state) setRegistration(state);
    };
    const app = AppState.addEventListener('change', (s) => {
      if (s === 'active') resync();
    });
    return () => {
      subs.forEach((s) => s.remove());
      app.remove();
    };
  }, [onServerEvent, setupGlasses]);

  const streaming = stream !== 'STOPPED' && stream !== 'CLOSED';
  const registered = registration === 'REGISTERED';
  const linked = registered || mock;

  function connectServer() {
    const url = normaliseServerUrl(urlInput);
    if (!url) {
      setServer({ connected: false, status: 'Enter the computer’s address, e.g. 192.168.1.10' });
      return;
    }
    setUrlInput(shortUrl(url));
    // a server with authentication wants its token on the socket URL
    const token = tokenInput.trim();
    const full = withoutToken(url) + (token ? `&token=${encodeURIComponent(token)}` : '');
    CubeGlasses.setPref('serverToken', token);
    CubeGlasses.setPref('serverUrl', full);
    CubeGlasses.connect(full);
  }

  async function start(q: VideoQuality = quality): Promise<boolean> {
    const perm = await CubeGlasses.requestCameraPermission();
    if (perm !== 'granted') {
      setStatus('Allow the glasses camera in the Meta AI app.');
      return false;
    }
    const r = await CubeGlasses.startStreaming(fps, q);
    if (r !== 'ok') setStatus(r.replace(/^error: /, ''));
    else setStatus('');
    await CubeGlasses.setKeepScreenOn(true);
    return r === 'ok';
  }

  async function stop() {
    await CubeGlasses.stopStreaming();
    await CubeGlasses.setKeepScreenOn(false);
  }

  /** The user tapped Start: start streaming and tell the server (shared with the web app). */
  async function startTapped() {
    if (await start()) CubeGlasses.send(JSON.stringify({ type: 'start' }));
  }

  /** The user tapped "Release glasses": stop and tell the server. */
  /** Unlink: tell the server we stopped (the web app returns to its Start screen), stop, unlink. */
  async function unlinkTapped() {
    CubeGlasses.send(JSON.stringify({ type: 'stop' }));
    if (streaming) await stop();
    CubeGlasses.startUnregistration();
  }

  async function releaseTapped() {
    CubeGlasses.send(JSON.stringify({ type: 'stop' }));
    await stop();
  }

  function setMicMuted(muted: boolean) {
    const value = muted ? 'off' : 'on';
    setSettings((s) => ({ ...s, mic: value })); // the server echoes `settings` back
    CubeGlasses.send(JSON.stringify({ type: 'settings', mic: value }));
  }

  async function allowMic() {
    if (micBlocked) {
      Linking.openSettings();
      return;
    }
    if (Platform.OS === 'android') {
      const r = await PermissionsAndroid.request(PermissionsAndroid.PERMISSIONS.RECORD_AUDIO);
      if (r === PermissionsAndroid.RESULTS.NEVER_ASK_AGAIN) setMicBlocked(true);
      if (r !== PermissionsAndroid.RESULTS.GRANTED) return;
    }
    const s = await CubeGlasses.setMicForwarding(true);
    if (s === 'no-permission' && Platform.OS === 'ios') setMicBlocked(true);
  }

  function chooseQuality(q: VideoQuality) {
    setQuality(q);
    CubeGlasses.setPref('quality', q);
    if (streaming) stop().then(() => start(q));
  }

  function chooseFps(f: number) {
    setFps(f);
    CubeGlasses.setPref('sendFps', String(f));
    CubeGlasses.setSendFps(f);
  }

  // While Advanced is open and frames flow: what the server really does with them.
  useEffect(() => {
    if (!advanced || !streaming || !server.connected) return;
    const url = statsUrl(launchUrl() ?? '');
    if (!url) return;
    let alive = true;
    const poll = async () => {
      try {
        const r = await fetch(url);
        if (alive && r.ok) setServerStats(await r.json());
      } catch {
        if (alive) setServerStats(null);
      }
    };
    poll();
    const id = setInterval(poll, 2000);
    return () => {
      alive = false;
      clearInterval(id);
    };
  }, [advanced, streaming, server.connected]);

  const shownStats = advanced && streaming && server.connected ? serverStats : null;
  const micSource = settings.mic_source ?? 'glasses';
  const voiceOutput = settings.voice_output ?? 'web';
  const micMuted = settings.mic === 'off';
  const needsMic = server.connected && !micMuted && micSource === 'glasses' && mic.status === 'no-permission';
  const setupDone = sdkReady && linked && streaming;

  return (
    <View style={styles.root}>
      <StatusBar style="light" />
      <ScrollView contentContainerStyle={styles.scroll} keyboardShouldPersistTaps="handled">
        <View style={styles.header}>
          <Text style={styles.brand}>CubeVision</Text>
          <View style={styles.headerState}>
            <Dot tone={server.connected ? 'ok' : 'off'} />
            <Text style={styles.headerStateText}>{server.connected ? 'Connected' : 'Offline'}</Text>
          </View>
        </View>

        <View style={styles.urlRow}>
          <TextInput
            style={styles.input}
            value={urlInput}
            onChangeText={setUrlInput}
            onSubmitEditing={connectServer}
            autoCapitalize="none"
            autoCorrect={false}
            keyboardType="url"
            returnKeyType="go"
            placeholder="Computer address, e.g. 192.168.1.10"
            placeholderTextColor={C.faint}
          />
          <Button label={server.connected ? 'Reconnect' : 'Connect'} onPress={connectServer} />
        </View>
        <View style={styles.urlRow}>
          <TextInput
            style={styles.input}
            value={tokenInput}
            onChangeText={setTokenInput}
            onSubmitEditing={connectServer}
            autoCapitalize="none"
            autoCorrect={false}
            secureTextEntry
            returnKeyType="go"
            placeholder={bakedDefaults().token ? 'Access token (built in)' : 'Access token (if the server asks for one)'}
            placeholderTextColor={C.faint}
          />
        </View>
        {!server.connected && !!server.status && <Text style={styles.hint}>{server.status}</Text>}

        {!setupDone && (
          <View style={styles.card}>
            <Step
              n={1}
              label="Allow permissions"
              done={sdkReady}
              active={!sdkReady}
              action={btBlocked ? 'Settings' : 'Allow'}
              onPress={() => (btBlocked ? Linking.openSettings() : setupGlasses(true))}
            />
            <Step
              n={2}
              label="Link glasses"
              done={linked}
              active={sdkReady && !linked}
              action="Link"
              onPress={() => CubeGlasses.startRegistration()}
            />
            <Step
              n={3}
              label="Start"
              done={streaming}
              active={sdkReady && linked && !streaming}
              action="Start"
              primary
              onPress={startTapped}
            />
          </View>
        )}

        <View style={styles.chips}>
          <Chip tone={server.connected ? 'ok' : 'bad'} label="Server" />
          <Chip tone={linked ? 'ok' : 'off'} label={mock ? 'Mock glasses' : 'Glasses'} />
          <Chip tone={streaming && fpsSent > 0 ? 'ok' : 'off'} label={streaming ? `Camera ${fpsSent} fps` : 'Camera off'} />
          <Chip
            tone={mic.on ? 'ok' : needsMic ? 'bad' : 'off'}
            label={
              micMuted
                ? 'Mic muted'
                : mic.on
                  ? mic.route === 'glasses'
                    ? 'Mic · glasses'
                    : 'Mic · phone'
                  : micSource === 'web'
                    ? 'Mic · web'
                    : 'Mic off'
            }
          />
          <Chip tone={voiceOutput === 'glasses' ? 'ok' : 'off'} label={`Voice · ${voiceOutput}`} />
        </View>

        {needsMic && (
          <Pressable style={styles.banner} onPress={allowMic}>
            <Text style={styles.bannerText}>The coach can’t hear you yet.</Text>
            <Text style={styles.bannerAction}>{micBlocked ? 'Open settings' : 'Allow mic'}</Text>
          </Pressable>
        )}

        <View style={[styles.card, styles.coachCard]}>
          {preview ? (
            <Image source={{ uri: preview }} style={styles.preview} resizeMode="cover" />
          ) : (
            <View style={[styles.preview, styles.previewEmpty]} />
          )}
          <View style={styles.coachText}>
            {!!coach.step && <Text style={styles.step}>{coach.step}</Text>}
            {coach.phase === 'scanning' && !coach.instruction && (
              <>
                <Text style={styles.step}>Scanning</Text>
                <View style={styles.bar}>
                  <View style={[styles.barFill, { width: `${(coach.stickers / 54) * 100}%` }]} />
                </View>
                <Text style={styles.hint}>{coach.stickers} / 54 stickers</Text>
              </>
            )}
            {!!coach.instruction && <Text style={styles.instruction}>{coach.instruction}</Text>}
            {!!coach.note && <Text style={styles.note}>{coach.note}</Text>}
            {!!coach.caption && <Text style={styles.caption}>“{coach.caption}”</Text>}
            {coach.phase === 'idle' && !coach.caption && (
              <Text style={styles.hint}>{streaming ? 'Look at your cube.' : 'Waiting to start.'}</Text>
            )}
          </View>
        </View>

        {!!status && <Text style={styles.hint}>{status}</Text>}
        {linked && !streaming && !status && (
          <Text style={styles.hint}>Glasses are free for normal use. Tap Start to hand them to the coach.</Text>
        )}

        <View style={styles.actions}>
          <Button label="Start over" onPress={() => CubeGlasses.send(JSON.stringify({ type: 'reset' }))} disabled={!server.connected} />
          <Button
            label={micMuted ? 'Unmute mic' : 'Mute mic'}
            primary={micMuted}
            onPress={() => setMicMuted(!micMuted)}
            disabled={!server.connected}
          />
          {streaming && <Button label="Release glasses" onPress={releaseTapped} />}
        </View>

        <Pressable onPress={() => setAdvanced((a) => !a)} style={styles.disclosure}>
          <Text style={styles.disclosureText}>{advanced ? '▾' : '▸'}  Advanced</Text>
        </Pressable>
        {advanced && (
          <View style={styles.card}>
            <Row label="Video quality">
              <Segmented
                options={[
                  { value: 'medium', label: 'Medium' },
                  { value: 'high', label: 'High' },
                ]}
                value={quality}
                onChange={(v) => chooseQuality(v as VideoQuality)}
              />
            </Row>
            <Row label="Frames sent">
              <Segmented
                options={FPS_OPTIONS.map((f) => ({ value: String(f), label: `${f} fps` }))}
                value={String(fps)}
                onChange={(v) => chooseFps(Number(v))}
              />
            </Row>
            {streaming && (
              <Text style={styles.hint}>
                {`Glasses ${glassesFps} fps → sent ${fpsSent} fps${linkDrops ? `, ${linkDrops}/s dropped (link busy)` : ''}`}
                {shownStats
                  ? `\nServer: processed ${shownStats.processed_fps.toFixed(1)} fps, vision ${Math.round(shownStats.ms?.vision?.p50 ?? 0)} ms, frame age at result ${shownStats.ms?.age?.p50 != null ? Math.round(shownStats.ms.age.p50) + ' ms' : '–'}`
                  : ''}
              </Text>
            )}
            <Row label="Mock glasses (phone camera)">
              <Switch
                value={mock}
                disabled={!sdkReady}
                trackColor={{ true: C.accentDim, false: C.line }}
                thumbColor={mock ? C.accent : C.muted}
                onValueChange={async (v) => {
                  if (v && Platform.OS === 'android') {
                    const r = await PermissionsAndroid.request(PermissionsAndroid.PERMISSIONS.CAMERA);
                    if (r !== PermissionsAndroid.RESULTS.GRANTED) return;
                  }
                  const r = await CubeGlasses.setMockGlasses(v);
                  if (r === 'ok') setMock(v);
                  else setStatus(r);
                }}
              />
            </Row>
            {registered && (
              <Row label="Glasses linked">
                <Button small label="Unlink" onPress={unlinkTapped} />
              </Row>
            )}
          </View>
        )}
      </ScrollView>
    </View>
  );
}

// ------------------------------------------------------------------ pieces

type Tone = 'ok' | 'bad' | 'off';

function Dot({ tone }: { tone: Tone }) {
  return <View style={[styles.dot, { backgroundColor: tone === 'ok' ? C.ok : tone === 'bad' ? C.bad : C.faint }]} />;
}

function Chip({ tone, label }: { tone: Tone; label: string }) {
  return (
    <View style={styles.chip}>
      <Dot tone={tone} />
      <Text style={[styles.chipText, tone === 'off' && { color: C.muted }]}>{label}</Text>
    </View>
  );
}

function Step(props: {
  n: number;
  label: string;
  done: boolean;
  active: boolean;
  action: string;
  primary?: boolean;
  onPress: () => void;
}) {
  return (
    <View style={styles.stepRow}>
      <View style={[styles.stepNum, props.done && styles.stepNumDone, props.active && styles.stepNumActive]}>
        <Text style={[styles.stepNumText, (props.done || props.active) && { color: C.bg }]}>
          {props.done ? '✓' : props.n}
        </Text>
      </View>
      <Text style={[styles.stepLabel, !props.active && !props.done && { color: C.faint }]}>{props.label}</Text>
      {props.active && <Button small primary={props.primary} label={props.action} onPress={props.onPress} />}
    </View>
  );
}

function Row({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <View style={styles.row}>
      <Text style={styles.rowLabel}>{label}</Text>
      {children}
    </View>
  );
}

function Segmented(props: {
  options: { value: string; label: string }[];
  value: string;
  onChange: (v: string) => void;
}) {
  return (
    <View style={styles.segmented}>
      {props.options.map((o) => (
        <Pressable
          key={o.value}
          onPress={() => props.onChange(o.value)}
          style={[styles.segment, o.value === props.value && styles.segmentOn]}
        >
          <Text style={[styles.segmentText, o.value === props.value && { color: C.text }]}>{o.label}</Text>
        </Pressable>
      ))}
    </View>
  );
}

function Button(props: { label: string; onPress: () => void; primary?: boolean; disabled?: boolean; small?: boolean }) {
  return (
    <Pressable
      onPress={props.onPress}
      disabled={props.disabled}
      style={({ pressed }) => [
        styles.button,
        props.small && styles.buttonSmall,
        props.primary && styles.buttonPrimary,
        (pressed || props.disabled) && { opacity: props.disabled ? 0.35 : 0.7 },
      ]}
    >
      <Text style={[styles.buttonText, props.primary && { color: C.bg }]}>{props.label}</Text>
    </Pressable>
  );
}

const C = {
  bg: '#0b0c0e',
  surface: '#15171a',
  line: '#24272c',
  text: '#eceef1',
  muted: '#8b9099',
  faint: '#555a62',
  accent: '#f5c542',
  accentDim: '#6b5a24',
  ok: '#3dd68c',
  bad: '#f26b6b',
};

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: C.bg },
  scroll: { padding: 16, paddingTop: (RNStatusBar.currentHeight ?? 24) + 16, paddingBottom: 48, gap: 12 },
  header: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', marginBottom: 4 },
  brand: { color: C.text, fontSize: 20, fontWeight: '700', letterSpacing: 0.2 },
  headerState: { flexDirection: 'row', alignItems: 'center', gap: 6 },
  headerStateText: { color: C.muted, fontSize: 13 },
  urlRow: { flexDirection: 'row', gap: 8, alignItems: 'center' },
  input: {
    flex: 1,
    color: C.text,
    backgroundColor: C.surface,
    borderRadius: 10,
    borderWidth: StyleSheet.hairlineWidth,
    borderColor: C.line,
    paddingHorizontal: 12,
    paddingVertical: 10,
    fontSize: 15,
  },
  hint: { color: C.muted, fontSize: 13 },
  card: { backgroundColor: C.surface, borderRadius: 14, padding: 14, gap: 12 },
  stepRow: { flexDirection: 'row', alignItems: 'center', gap: 12, minHeight: 34 },
  stepNum: {
    width: 24,
    height: 24,
    borderRadius: 12,
    borderWidth: 1,
    borderColor: C.faint,
    alignItems: 'center',
    justifyContent: 'center',
  },
  stepNumDone: { backgroundColor: C.ok, borderColor: C.ok },
  stepNumActive: { backgroundColor: C.accent, borderColor: C.accent },
  stepNumText: { color: C.faint, fontSize: 12, fontWeight: '700' },
  stepLabel: { color: C.text, fontSize: 15, flex: 1 },
  chips: { flexDirection: 'row', flexWrap: 'wrap', gap: 6 },
  chip: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    paddingHorizontal: 10,
    paddingVertical: 5,
    borderRadius: 99,
    backgroundColor: C.surface,
  },
  chipText: { color: C.text, fontSize: 12 },
  dot: { width: 7, height: 7, borderRadius: 4 },
  banner: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    backgroundColor: '#2a1a1a',
    borderRadius: 12,
    paddingHorizontal: 14,
    paddingVertical: 12,
  },
  bannerText: { color: C.text, fontSize: 14 },
  bannerAction: { color: C.accent, fontSize: 14, fontWeight: '700' },
  coachCard: { flexDirection: 'row', alignItems: 'flex-start', gap: 14 },
  preview: { width: 84, aspectRatio: 9 / 16, borderRadius: 8, backgroundColor: '#000' },
  previewEmpty: { borderWidth: StyleSheet.hairlineWidth, borderColor: C.line },
  coachText: { flex: 1, gap: 8 },
  step: { color: C.muted, fontSize: 12, fontWeight: '600', letterSpacing: 0.4 },
  instruction: { color: C.text, fontSize: 20, fontWeight: '600', lineHeight: 26 },
  note: { color: C.bad, fontSize: 14 },
  caption: { color: C.muted, fontSize: 15, lineHeight: 21 },
  bar: { height: 4, borderRadius: 2, backgroundColor: C.line, overflow: 'hidden' },
  barFill: { height: 4, backgroundColor: C.accent },
  actions: { flexDirection: 'row', gap: 8 },
  disclosure: { paddingVertical: 6 },
  disclosureText: { color: C.muted, fontSize: 13 },
  row: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', gap: 12 },
  rowLabel: { color: C.text, flex: 1, fontSize: 14 },
  segmented: { flexDirection: 'row', backgroundColor: C.bg, borderRadius: 8, padding: 2 },
  segment: { paddingHorizontal: 10, paddingVertical: 6, borderRadius: 6 },
  segmentOn: { backgroundColor: C.line },
  segmentText: { color: C.muted, fontSize: 13 },
  button: {
    backgroundColor: C.line,
    borderRadius: 10,
    paddingVertical: 10,
    paddingHorizontal: 16,
    alignItems: 'center',
  },
  buttonSmall: { paddingVertical: 6, paddingHorizontal: 12, borderRadius: 8 },
  buttonPrimary: { backgroundColor: C.accent },
  buttonText: { color: C.text, fontSize: 14, fontWeight: '600' },
});
