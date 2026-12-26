// Realistic procedural 6-cylinder turbodiesel + 4-speed drivetrain + tire/mud/water/coastal-wind DSP.
// Runs off the main thread in 128-sample blocks with zero external audio files.

class EstuaryAudioProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.crankPhase = 0;
    this.subPhase = 0;
    this.turboPhase = 0;
    this.rngL = 2463534242;
    this.rngR = 1357924681;

    // Resonant low-pass state for warm diesel exhaust muffler
    this.exLp1 = 0;
    this.exLp2 = 0;
    // Decorrelated stereo noise filter states for coastal wind, sand/gravel tires, water wash, mud squelch
    this.windLpL = 0;
    this.windLp2L = 0;
    this.windLpR = 0;
    this.windLp2R = 0;
    this.splashLpL = 0;
    this.splashLp2L = 0;
    this.splashLpR = 0;
    this.splashLp2R = 0;
    this.grassLpL = 0;
    this.grassSubL = 0;
    this.grassLpR = 0;
    this.grassSubR = 0;
    this.wavePhase = 0;
    this.surfPhase = 0;
    this.surfLpL = 0;
    this.surfLpR = 0;
    this.gullCooldown = 4.5;
    this.gullAge = 99;
    this.gullPhase = 0;
    this.gullPan = 0.5;
    this.mudLp = 0;
    this.tireLp = 0;
    this.rpmSmooth = 720; // idle RPM

    this.throttleRpm = 0.15;
    this.slip = 0;
    this.splash = 0;
    this.grass = 0;
    this.flood = 0;
    this.speed = 0;
    this.floating = 0;
    this.master = 0.4;

    this.port.onmessage = (e) => {
      const d = e.data;
      if (!d) return;
      if (typeof d.rpm === 'number') this.throttleRpm = d.rpm;
      if (typeof d.slip === 'number') this.slip = d.slip;
      if (typeof d.splash === 'number') this.splash = d.splash;
      if (typeof d.grass === 'number') this.grass = d.grass;
      if (typeof d.flood === 'number') this.flood = d.flood;
      if (typeof d.speed === 'number') this.speed = d.speed;
      if (typeof d.floating === 'number') this.floating = d.floating;
      if (typeof d.master === 'number') this.master = d.master;
    };
  }

  nextNoiseL() {
    let x = this.rngL;
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    this.rngL = x >>> 0;
    return (this.rngL / 4294967295) * 2 - 1;
  }

  nextNoiseR() {
    let x = this.rngR;
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    this.rngR = x >>> 0;
    return (this.rngR / 4294967295) * 2 - 1;
  }

  process(_inputs, outputs) {
    const out = outputs[0];
    if (!out || out.length === 0) return true;
    const ch0 = out[0];
    const ch1 = out[1] || ch0;
    const invSr = 1 / sampleRate;

    // Simulate realistic 4-speed gearbox RPM curve (720 idle -> 2850 redline)
    const speedKmh = this.speed * 3.6;
    const gear = speedKmh < 14 ? 1 : speedKmh < 28 ? 2 : speedKmh < 44 ? 3 : 4;
    const gearRatio = gear === 1 ? 1.0 : gear === 2 ? 0.62 : gear === 3 ? 0.42 : 0.30;
    const loadRpm = 720 + speedKmh * 52 * gearRatio + this.throttleRpm * 980;
    const engineAlive = Math.max(0, 1 - this.flood * 1.2);
    const targetRpm = Math.min(2950, loadRpm) * engineAlive;

    const windGain = 0.045 + Math.min(0.11, this.speed * 0.006);
    const splashGain = this.splash * 0.16;
    const mudGain = this.slip * 0.16;
    const tireRollGain = this.floating > 0.5 ? 0 : Math.min(0.12, this.speed * 0.010);

    for (let i = 0; i < ch0.length; i++) {
      // Smooth RPM inertia
      this.rpmSmooth += (targetRpm - this.rpmSmooth) * 0.0008;
      const rpm = Math.max(0, this.rpmSmooth);

      // 6-cylinder 4-stroke fires 3 times per crankshaft revolution: f_fire = (rpm / 60) * 3
      const fireHz = (rpm / 60) * 3.0;
      this.crankPhase += fireHz * invSr;
      if (this.crankPhase >= 1) this.crankPhase -= 1;
      // Half-order crankshaft sub-harmonic for deep inline-6 diesel exhaust rumble
      this.subPhase += (fireHz * 0.5) * invSr;
      if (this.subPhase >= 1) this.subPhase -= 1;

      const nL = this.nextNoiseL();
      const nR = this.nextNoiseR();
      const nM = (nL + nR) * 0.5;

      // Asymmetric combustion pulse + deep inline-6 sub-rumble
      const p = this.crankPhase;
      const pulse =
        Math.sin(p * 6.283185) +
        0.52 * Math.sin(p * 12.56637 + 0.4) +
        0.24 * Math.sin(p * 18.84955 + 0.9) +
        0.34 * Math.sin(this.subPhase * 6.283185);
      // Subtle diesel injector knock (band-limited burst near TDC)
      const knock = p < 0.13 ? (1 - p / 0.13) * nM * 0.32 : 0;
      const rawEngine = (pulse * 0.42 + knock * 0.28) * (rpm > 120 ? 0.18 + this.throttleRpm * 0.16 : 0);

      // Two-pole warm exhaust muffler low-pass filter (opens up smoothly under load)
      const cutoff = Math.min(0.32, (110 + rpm * 0.095 + this.throttleRpm * 145) * invSr * 6.28);
      this.exLp1 += (rawEngine - this.exLp1) * cutoff;
      this.exLp2 += (this.exLp1 - this.exLp2) * cutoff;

      // Subtle turbocharger spool whistle under heavy throttle above 1350 RPM
      const turboLoad = Math.max(0, (rpm - 1350) / 1500) * this.throttleRpm;
      const turboHz = 1650 + turboLoad * 1850;
      this.turboPhase += turboHz * invSr;
      if (this.turboPhase >= 1) this.turboPhase -= 1;
      const turboWhistle = Math.sin(this.turboPhase * 6.283185) * turboLoad * 0.016;

      const engineOut = this.exLp2 * 1.65 + turboWhistle;

      // True stereo decorrelated coastal wind
      this.windLpL += (nL - this.windLpL) * 0.025;
      this.windLp2L += (this.windLpL - this.windLp2L) * 0.06;
      this.windLpR += (nR - this.windLpR) * 0.025;
      this.windLp2R += (this.windLpR - this.windLp2R) * 0.06;
      const windL = this.windLp2L * windGain;
      const windR = this.windLp2R * windGain;

      // Tire roll on damp sand/gravel
      this.tireLp += (nM - this.tireLp) * 0.14;
      const tireRoll = (this.tireLp - (this.windLpL + this.windLpR) * 0.5) * tireRollGain;

      // Slow organic coastal wave / brush modulation for relaxing natural water & soft grass motion
      this.wavePhase += 0.35 * invSr;
      if (this.wavePhase >= 1) this.wavePhase -= 1;
      const waveSwell = 0.78 + 0.22 * Math.sin(this.wavePhase * 6.283185);

      // Soft, warm, relaxing stereo water wading & gentle lapping wash (2-pole low-pass, never harsh hiss)
      const waterCut = 0.045 + this.splash * 0.065;
      this.splashLpL += (nL - this.splashLpL) * waterCut;
      this.splashLp2L += (this.splashLpL - this.splashLp2L) * (waterCut * 0.85);
      this.splashLpR += (nR - this.splashLpR) * waterCut;
      this.splashLp2R += (this.splashLpR - this.splashLp2R) * (waterCut * 0.85);
      const splashL = this.splashLp2L * splashGain * waveSwell;
      const splashR = this.splashLp2R * splashGain * waveSwell;

      // Wet mud squelch & suction
      this.mudLp += (nM - this.mudLp) * 0.075;
      const squelchMod = 0.45 + 0.55 * Math.sin(this.crankPhase * 12.566);
      const mud = this.mudLp * squelchMod * mudGain;

      // Soft, low, hushed grass-blade brush (warm band-passed 120 to 550 Hz rustle, never high-pitched static!)
      this.grassLpL += (nL - this.grassLpL) * 0.055;
      this.grassSubL += (this.grassLpL - this.grassSubL) * 0.012;
      this.grassLpR += (nR - this.grassLpR) * 0.055;
      this.grassSubR += (this.grassLpR - this.grassSubR) * 0.012;
      const grassEnv = 0.72 + 0.28 * Math.sin(this.wavePhase * 18.84955);
      const grassL = (this.grassLpL - this.grassSubL) * this.grass * 0.095 * grassEnv;
      const grassR = (this.grassLpR - this.grassSubR) * this.grass * 0.095 * grassEnv;

      // Distant rhythmic coastal ocean surf (~9-second rolling swell, relaxing even when parked)
      this.surfPhase += 0.11 * invSr;
      if (this.surfPhase >= 1) this.surfPhase -= 1;
      const surfEnv = 0.35 + 0.65 * Math.pow(0.5 + 0.5 * Math.sin(this.surfPhase * 6.283185), 2.2);
      const surfCut = 0.022 + surfEnv * 0.024;
      this.surfLpL += (nL - this.surfLpL) * surfCut;
      this.surfLpR += (nR - this.surfLpR) * surfCut;
      const surfL = this.surfLpL * surfEnv * 0.055;
      const surfR = this.surfLpR * surfEnv * 0.055;

      // Occasional distant coastal gull call (soft, far-away pitched glissando every ~10 to 16s)
      let gullL = 0;
      let gullR = 0;
      this.gullCooldown -= invSr;
      if (this.gullCooldown <= 0) {
        this.gullAge = 0;
        this.gullPhase = 0;
        this.gullPan = 0.25 + ((this.rngL & 1023) / 1023) * 0.5;
        this.gullCooldown = 10.5 + ((this.rngR & 1023) / 1023) * 6.5;
      }
      if (this.gullAge < 0.72) {
        this.gullAge += invSr;
        const gt = this.gullAge;
        // Two-syllable distant gull cry ("kyow-kyow") with soft attack/decay
        const seg = gt < 0.34 ? gt / 0.34 : gt > 0.42 ? (gt - 0.42) / 0.30 : -1;
        if (seg >= 0 && seg <= 1) {
          const env = Math.sin(seg * Math.PI) * (gt < 0.34 ? 1.0 : 0.72);
          const freq = 1480 - seg * 460 + Math.sin(seg * 18.0) * 28;
          this.gullPhase += freq * invSr;
          if (this.gullPhase >= 1) this.gullPhase -= 1;
          const tone = (Math.sin(this.gullPhase * 6.283185) + 0.28 * Math.sin(this.gullPhase * 12.56637)) * env * 0.016;
          gullL = tone * (1 - this.gullPan);
          gullR = tone * this.gullPan;
        }
      }

      // Flooded engine sputter & underwater bubbles
      const sputter =
        this.flood > 0.05
          ? Math.sin(this.crankPhase * 18.84) * this.flood * this.mudLp * 0.28
          : 0;

      ch0[i] = Math.tanh((engineOut + windL + surfL + gullL + tireRoll + splashL + mud + grassL + sputter) * this.master);
      if (ch1 !== ch0) {
        ch1[i] = Math.tanh((engineOut + windR + surfR + gullR + tireRoll + splashR + mud + grassR + sputter) * this.master);
      }
    }
    return true;
  }
}

registerProcessor('estuary-audio', EstuaryAudioProcessor);
