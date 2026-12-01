// AudioWorklet: converts the mic stream (at the AudioContext's native rate) to
// 16 kHz mono PCM16 and posts 100 ms chunks (1600 samples) to the main thread.
class PcmCapture extends AudioWorkletProcessor {
  constructor() {
    super()
    this.ratio = sampleRate / 16000 // `sampleRate` is a worklet global
    this.pos = 0                    // fractional read position into the input
    this.acc = 0
    this.n = 0
    this.out = new Int16Array(1600)
    this.len = 0
  }

  process(inputs) {
    const ch = inputs[0] && inputs[0][0]
    if (!ch) return true
    // Box-filter decimation: average the input samples that fall in each output slot.
    for (let i = 0; i < ch.length; i++) {
      this.acc += ch[i]
      this.n++
      this.pos += 1
      if (this.pos >= this.ratio) {
        this.pos -= this.ratio
        const s = Math.max(-1, Math.min(1, this.acc / this.n))
        this.out[this.len++] = s < 0 ? s * 0x8000 : s * 0x7fff
        this.acc = 0
        this.n = 0
        if (this.len === this.out.length) {
          this.port.postMessage(this.out.buffer, [this.out.buffer])
          this.out = new Int16Array(1600)
          this.len = 0
        }
      }
    }
    return true
  }
}
registerProcessor('pcm-capture', PcmCapture)
