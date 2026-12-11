import type { VehicleTelemetry } from '../sim/vehicle.ts';

export class EstuaryAudio {
  private ctx: AudioContext | null = null;
  private worklet: AudioWorkletNode | null = null;
  private started = false;
  private starting = false;
  muted = false;
  volume = 0.4; // Calm 40% default

  async unlock(): Promise<void> {
    if (this.started || this.starting) {
      if (this.ctx && this.ctx.state === 'suspended') {
        await this.ctx.resume();
      }
      return;
    }
    this.starting = true;
    try {
      const ctx = new AudioContext();
      await ctx.audioWorklet.addModule('/audio/estuary-worklet.js');
      const node = new AudioWorkletNode(ctx, 'estuary-audio', {
        numberOfOutputs: 1,
        outputChannelCount: [2],
      });
      node.connect(ctx.destination);
      if (ctx.state === 'suspended') await ctx.resume();
      this.ctx = ctx;
      this.worklet = node;
      this.started = true;
    } catch {
      // Ignore audio errors in headless browsers without audio devices
    } finally {
      this.starting = false;
    }
  }

  update(telemetry: VehicleTelemetry): void {
    if (!this.worklet) return;
    this.worklet.port.postMessage({
      rpm: telemetry.rpmNorm,
      slip: telemetry.slipIntensity,
      splash: telemetry.splashIntensity,
      grass: telemetry.grassRustle,
      flood: telemetry.floodLevel,
      speed: telemetry.speedMs,
      floating: telemetry.floating ? 1 : 0,
      master: this.muted ? 0 : this.volume,
    });
  }

  /** Plays a heavy damped chassis thud on solid obstacle impact. */
  playImpact(impulse: number): void {
    if (!this.ctx || this.muted || this.ctx.state !== 'running') return;
    const now = this.ctx.currentTime;
    const strength = Math.min(1, Math.max(0.15, impulse));
    const osc = this.ctx.createOscillator();
    const gain = this.ctx.createGain();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(115 + strength * 60, now);
    osc.frequency.exponentialRampToValueAtTime(34, now + 0.18);
    gain.gain.setValueAtTime(0.001, now);
    gain.gain.exponentialRampToValueAtTime(0.28 * strength * this.volume, now + 0.012);
    gain.gain.exponentialRampToValueAtTime(0.0005, now + 0.22);
    osc.connect(gain);
    gain.connect(this.ctx.destination);
    osc.start(now);
    osc.stop(now + 0.24);
  }

  /** Plays a crisp nautical chime when tagging a channel beacon. */
  playBeaconChime(): void {
    if (!this.ctx || this.muted || this.ctx.state !== 'running') return;
    const now = this.ctx.currentTime;
    for (const [freq, delay] of [
      [587.33, 0],
      [880.0, 0.09],
    ] as const) {
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(freq, now + delay);
      gain.gain.setValueAtTime(0.001, now + delay);
      gain.gain.exponentialRampToValueAtTime(0.14 * this.volume, now + delay + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0005, now + delay + 0.55);
      osc.connect(gain);
      gain.connect(this.ctx.destination);
      osc.start(now + delay);
      osc.stop(now + delay + 0.6);
    }
  }

  setPaused(paused: boolean): void {
    if (!this.ctx) return;
    if (paused && this.ctx.state === 'running') {
      void this.ctx.suspend();
    } else if (!paused && this.ctx.state === 'suspended') {
      void this.ctx.resume();
    }
  }

  destroy(): void {
    if (this.worklet) this.worklet.disconnect();
    if (this.ctx) void this.ctx.close();
    this.worklet = null;
    this.ctx = null;
    this.started = false;
  }
}
