// Ring-buffer AudioWorkletProcessor for smooth, click-free 24 kHz Int16 PCM playback.
// Linearly resamples from 24 kHz to the AudioContext's native sampleRate (typically 48 kHz)
// and emits { type: "speaking", speaking: boolean, bufferedMs: number } for smart ducking.

class LivePlaybackProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.sourceRate = 24000;
    this.step = this.sourceRate / sampleRate; // e.g. 0.5 at 48 kHz
    this.capacity = 24000 * 12; // 12 s ring buffer @ 24 kHz
    this.ring = new Float32Array(this.capacity);
    this.readIdx = 0;
    this.writeIdx = 0;
    this.available = 0;

    this.frac = 0;
    this.currentSample = 0;
    this.nextSample = 0;
    this.hasPrimed = false;

    this.speaking = false;
    this.minStartSamples = 480; // 20 ms jitter cushion @ 24 kHz
    this.fadeSamples = Math.max(16, Math.round(sampleRate * 0.005)); // 5 ms de-click
    this.fadeGain = 0;
    this.fadeTarget = 0;
    this.lastStatusFrame = 0;

    this.port.onmessage = (event) => {
      const msg = event.data;
      if (!msg) return;
      if (msg.type === "clear") {
        this.readIdx = 0;
        this.writeIdx = 0;
        this.available = 0;
        this.frac = 0;
        this.hasPrimed = false;
        this.fadeTarget = 0;
        if (this.speaking) {
          this.speaking = false;
          this.port.postMessage({ type: "speaking", speaking: false, bufferedMs: 0 });
        }
        return;
      }
      if (msg.type === "chunk" && msg.pcm) {
        const samples = new Int16Array(msg.pcm);
        this.enqueue(samples);
      }
    };
  }

  enqueue(int16Samples) {
    const n = int16Samples.length;
    if (n === 0) return;

    // If buffer would overflow (>12 s queued), drop oldest audio to keep live latency bounded
    const overflow = this.available + n - this.capacity;
    if (overflow > 0) {
      const drop = Math.min(overflow, this.available);
      this.readIdx = (this.readIdx + drop) % this.capacity;
      this.available -= drop;
    }

    for (let i = 0; i < n; i++) {
      this.ring[this.writeIdx] = int16Samples[i] / 32768.0;
      this.writeIdx++;
      if (this.writeIdx >= this.capacity) {
        this.writeIdx = 0;
      }
    }
    this.available += n;
  }

  popSourceSample() {
    if (this.available <= 0) {
      return null;
    }
    const s = this.ring[this.readIdx];
    this.readIdx++;
    if (this.readIdx >= this.capacity) {
      this.readIdx = 0;
    }
    this.available--;
    return s;
  }

  process(_inputs, outputs) {
    const output = outputs[0];
    if (!output || output.length === 0) {
      return true;
    }
    const ch0 = output[0];
    const ch1 = output.length > 1 ? output[1] : null;
    const frames = ch0.length;

    if (!this.speaking && this.available >= this.minStartSamples) {
      this.speaking = true;
      this.fadeTarget = 1;
      this.port.postMessage({
        type: "speaking",
        speaking: true,
        bufferedMs: Math.round((this.available / this.sourceRate) * 1000),
      });
    }

    if (this.speaking && !this.hasPrimed && this.available >= 2) {
      this.currentSample = this.popSourceSample();
      this.nextSample = this.popSourceSample();
      this.frac = 0;
      this.hasPrimed = true;
    }

    const fadeStep = 1.0 / this.fadeSamples;

    for (let i = 0; i < frames; i++) {
      let sample = 0;
      if (this.speaking && this.hasPrimed) {
        sample = this.currentSample + (this.nextSample - this.currentSample) * this.frac;
        this.frac += this.step;
        while (this.frac >= 1.0) {
          this.frac -= 1.0;
          this.currentSample = this.nextSample;
          const popped = this.popSourceSample();
          if (popped === null) {
            this.nextSample = 0;
            this.hasPrimed = false;
            this.speaking = false;
            this.fadeTarget = 0;
            this.port.postMessage({ type: "speaking", speaking: false, bufferedMs: 0 });
            break;
          }
          this.nextSample = popped;
        }
      }

      if (this.fadeGain < this.fadeTarget) {
        this.fadeGain = Math.min(1, this.fadeGain + fadeStep);
      } else if (this.fadeGain > this.fadeTarget) {
        this.fadeGain = Math.max(0, this.fadeGain - fadeStep);
      }

      const outVal = sample * this.fadeGain;
      ch0[i] = outVal;
      if (ch1) {
        ch1[i] = outVal;
      }
    }

    return true;
  }
}

registerProcessor("live-playback-processor", LivePlaybackProcessor);
