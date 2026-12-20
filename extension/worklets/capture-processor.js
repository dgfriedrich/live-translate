// AudioWorkletProcessor that downsamples un-ducked tab audio to 16 kHz mono Int16 PCM
// in 40 ms frames (640 samples = 1280 bytes) while reporting frame RMS for the popup meter.

class LiveCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.targetRate = 16000;
    this.frameSamples = 640; // 40 ms @ 16 kHz
    this.ratio = sampleRate / this.targetRate;
    this.phase = 0;
    this.prevSample = 0;
    this.buffer = new Int16Array(this.frameSamples);
    this.offset = 0;
    this.energyAcc = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) {
      return true;
    }

    const ch0 = input[0];
    const ch1 = input.length > 1 ? input[1] : null;
    const len = ch0.length;

    for (let i = 0; i < len; i++) {
      const mono = ch1 ? 0.5 * (ch0[i] + ch1[i]) : ch0[i];

      while (this.phase < 1.0) {
        const interp = this.prevSample + (mono - this.prevSample) * this.phase;
        const clamped = Math.max(-1, Math.min(1, interp));
        this.buffer[this.offset++] = clamped < 0 ? clamped * 32768 : clamped * 32767;
        this.energyAcc += clamped * clamped;

        if (this.offset >= this.frameSamples) {
          const rms = Math.sqrt(this.energyAcc / this.frameSamples);
          const payload = this.buffer.buffer.slice(0);
          this.port.postMessage({ pcm: payload, rms }, [payload]);
          this.offset = 0;
          this.energyAcc = 0;
        }
        this.phase += this.ratio;
      }

      this.phase -= 1.0;
      this.prevSample = mono;
    }

    return true;
  }
}

registerProcessor("live-capture-processor", LiveCaptureProcessor);
