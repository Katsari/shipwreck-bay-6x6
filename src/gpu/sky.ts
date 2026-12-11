import { srgbToLinear } from '@typegpu/color';
import { environment, shading } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, type TgpuUniform } from 'typegpu';

// Crisp, simple, realistic coastal sky palette across every hour of the day
const DAY_ZENITH = srgbToLinear(d.vec3f(0.09, 0.42, 0.86));
const DAY_MID = srgbToLinear(d.vec3f(0.28, 0.62, 0.93));
const DAY_HORIZON = srgbToLinear(d.vec3f(0.76, 0.89, 0.97));
const DAY_CLOUD_LIT = srgbToLinear(d.vec3f(1.0, 0.995, 0.98));
const DAY_CLOUD_SHADOW = srgbToLinear(d.vec3f(0.60, 0.70, 0.84));

// Warm coastal golden hour / sunset (radiant apricot-gold horizon, deep serene cobalt zenith)
const GOLD_ZENITH = srgbToLinear(d.vec3f(0.10, 0.22, 0.50));
const GOLD_MID = srgbToLinear(d.vec3f(0.38, 0.44, 0.64));
const GOLD_HORIZON = srgbToLinear(d.vec3f(0.95, 0.62, 0.36));
const GOLD_CLOUD_LIT = srgbToLinear(d.vec3f(1.0, 0.82, 0.56));
const GOLD_CLOUD_SHADOW = srgbToLinear(d.vec3f(0.28, 0.29, 0.44));

// Tranquil moonlit coastal night (deep midnight indigo + subtle silver-blue horizon)
const NIGHT_ZENITH = srgbToLinear(d.vec3f(0.008, 0.018, 0.056));
const NIGHT_MID = srgbToLinear(d.vec3f(0.018, 0.038, 0.098));
const NIGHT_HORIZON = srgbToLinear(d.vec3f(0.044, 0.078, 0.155));
const NIGHT_CLOUD_LIT = srgbToLinear(d.vec3f(0.12, 0.17, 0.27));
const NIGHT_CLOUD_SHADOW = srgbToLinear(d.vec3f(0.018, 0.030, 0.064));

const smoothFbm = (p: d.v2f) => {
  'use gpu';
  let sum = d.f32(0);
  let amp = d.f32(0.52);
  let pos = d.vec2f(p);
  for (let i = 0; i < 4; i++) {
    sum += (perlin2d.sample(pos) * 0.5 + 0.5) * amp;
    pos = std.add(std.mul(2.04, pos), d.vec2f(11.7, 6.3));
    amp *= 0.48;
  }
  return sum;
};

/**
 * Baked HDR coastal sky environment: velvety Rayleigh/Mie atmospheric gradient,
 * delicate high-altitude silky cirrus veils, and light airy coastal cumulus wisps.
 */
export const coastalSky = (direction: d.v3f) => {
  'use gpu';
  const dir = std.normalize(direction);
  const sunDir = std.normalize(shading.settings().sunDirection);
  const sunCol = shading.settings().sunColor;
  const sunInt = shading.settings().sunIntensity;
  const isDayOrSunset = std.smoothstep(0.28, 0.55, sunInt);
  const sunElev = sunDir.y;

  const goldFactor = std.smoothstep(-0.02, 0.14, sunElev) * isDayOrSunset;
  const dayFactor = std.smoothstep(0.08, 0.36, sunElev) * isDayOrSunset;

  const zenithCol = std.mix(std.mix(NIGHT_ZENITH, GOLD_ZENITH, goldFactor), DAY_ZENITH, dayFactor);
  const midCol = std.mix(std.mix(NIGHT_MID, GOLD_MID, goldFactor), DAY_MID, dayFactor);
  const horizonCol = std.mix(std.mix(NIGHT_HORIZON, GOLD_HORIZON, goldFactor), DAY_HORIZON, dayFactor);

  // Smooth, realistic exponential atmospheric gradient
  const elev = std.saturate(dir.y);
  let sky = std.mix(horizonCol, midCol, std.pow(elev, 0.48));
  sky = std.mix(sky, zenithCol, std.smoothstep(0.14, 0.82, elev));

  // Blend subtle physical Rayleigh/Mie daylight scattering during daytime & sunset
  const phys = std.min(environment.daylight(dir), d.vec3f(1.6));
  sky = std.mix(sky, phys, d.f32(0.24) * goldFactor);

  // Luminous Mie solar aureole (or soft cool moonlight halo at night)
  const sunAmt = std.saturate(std.dot(dir, sunDir));
  const horizonGlow = std.exp(-std.abs(dir.y) * 7.5) * std.pow(sunAmt, 2.5) * goldFactor * (1.0 - dayFactor * 0.62);
  const glowTint = std.mix(d.vec3f(0.42, 0.60, 0.92), sunCol, isDayOrSunset);
  const aureole = std.mul(
    std.pow(sunAmt, 10.0) * (0.08 + 0.08 * isDayOrSunset) +
      std.pow(sunAmt, 64.0) * (0.28 + 0.22 * isDayOrSunset) +
      horizonGlow * 0.48,
    glowTint,
  );
  sky = std.add(sky, aureole);

  if (dir.y > 0.008) {
    // Gentle dome projection with domain-warped wind-sheared clouds (soft, airy, never noisy blotches)
    const denom = dir.y + 0.18;
    const uv = d.vec2f(dir.x / denom, dir.z / denom);
    const warp = d.vec2f(
      perlin2d.sample(std.mul(0.45, uv)) * 0.42,
      perlin2d.sample(std.add(std.mul(0.45, uv), d.vec2f(5.2, -3.8))) * 0.42,
    );

    // 1) Delicate silky high-altitude cirrus wisps sweeping gracefully across the sky
    const cirrusUv = d.vec2f(uv.x * 1.15 + uv.y * 0.45 + warp.x * 0.6, uv.y * 0.34 + warp.y * 0.35);
    const cirrusMask = std.smoothstep(0.56, 0.78, smoothFbm(cirrusUv)) * 0.32 * std.smoothstep(0.06, 0.30, dir.y);

    // 2) A few light, sculpted coastal cumulus puffs (~20% coverage — airy and open, never crowded!)
    const cumUv = std.add(std.mul(0.82, std.add(uv, std.mul(0.65, warp))), d.vec2f(1.8, -2.1));
    const dBase = smoothFbm(cumUv) + std.smoothstep(0.28, 0.05, dir.y) * 0.08;
    const coverage = std.smoothstep(0.57, 0.67, dBase);

    const sunShift = d.vec2f(sunDir.x * 0.14, sunDir.z * 0.14);
    const dSun = smoothFbm(std.add(cumUv, sunShift)) + std.smoothstep(0.28, 0.05, dir.y) * 0.08;
    const litFactor = std.saturate(0.42 + (dBase - dSun) * 4.2 + sunAmt * 0.25);

    const cLit = std.mix(std.mix(NIGHT_CLOUD_LIT, GOLD_CLOUD_LIT, goldFactor), DAY_CLOUD_LIT, dayFactor);
    const cShad = std.mix(std.mix(NIGHT_CLOUD_SHADOW, GOLD_CLOUD_SHADOW, goldFactor), DAY_CLOUD_SHADOW, dayFactor);
    const cloudCol = std.mix(cShad, std.mul(1.22, cLit), litFactor);
    const rim = std.mul(std.pow(sunAmt, 6.0) * 0.36 * coverage * (1.0 - coverage * 0.5), glowTint);

    const horizonFade = std.smoothstep(0.01, 0.11, dir.y);
    sky = std.mix(sky, std.mul(1.08, cLit), cirrusMask * horizonFade);
    sky = std.mix(sky, std.add(cloudCol, rim), coverage * horizonFade * 0.94);
  }

  // Silky coastal horizon air veil
  const mistBand = std.exp(-std.abs(dir.y) * 14.0);
  sky = std.mix(sky, horizonCol, mistBand * 0.42);

  return sky;
};

/**
 * Full-resolution visual sky backdrop: starts from the baked HDR atmospheric sky gradient,
 * overlays crisp, slowly drifting full-res cirrus wisps and sculpted sunlit coastal cumulus banks
 * (moving in lockstep with ground cloud shadows), plus an un-pixelated sun/moon disc and stars at night.
 */
const starField = environment.stars({ cells: 110, chance: 0.18, size: 0.85 });

export function createCoastalSkyBackdrop(timeUniform: TgpuUniform<d.F32>) {
  return (direction: d.v3f) => {
    'use gpu';
    const dir = std.normalize(direction);
    const sunSettings = shading.settings();
    const sunDir = std.normalize(sunSettings.sunDirection);
    const sunCol = sunSettings.sunColor;
    const sunInt = sunSettings.sunIntensity;
    const isDayOrSunset = std.smoothstep(0.28, 0.55, sunInt);
    const sunElev = sunDir.y;

    const goldFactor = std.smoothstep(-0.02, 0.14, sunElev) * isDayOrSunset;
    const dayFactor = std.smoothstep(0.08, 0.36, sunElev) * isDayOrSunset;

    const zenithCol = std.mix(std.mix(NIGHT_ZENITH, GOLD_ZENITH, goldFactor), DAY_ZENITH, dayFactor);
    const midCol = std.mix(std.mix(NIGHT_MID, GOLD_MID, goldFactor), DAY_MID, dayFactor);
    const horizonCol = std.mix(std.mix(NIGHT_HORIZON, GOLD_HORIZON, goldFactor), DAY_HORIZON, dayFactor);

    // Crisp full-resolution Rayleigh/Mie atmospheric sky gradient
    const elev = std.saturate(dir.y);
    let col = std.mix(horizonCol, midCol, std.pow(elev, 0.48));
    col = std.mix(col, zenithCol, std.smoothstep(0.14, 0.82, elev));

    // Blend subtle physical scattering & baked horizon luminance
    const baked = environment.backdrop(dir);
    col = std.mix(col, baked, d.f32(0.24));

    const sunAmt = std.saturate(std.dot(dir, sunDir));
    const horizonGlow =
      std.exp(-std.abs(dir.y) * 7.5) * std.pow(sunAmt, 2.5) * goldFactor * (1.0 - dayFactor * 0.62);
    const glowTint = std.mix(d.vec3f(0.42, 0.60, 0.92), sunCol, isDayOrSunset);
    const aureole = std.mul(
      std.pow(sunAmt, 10.0) * (0.08 + 0.08 * isDayOrSunset) +
        std.pow(sunAmt, 64.0) * (0.28 + 0.22 * isDayOrSunset) +
        horizonGlow * 0.48,
      glowTint,
    );
    col = std.add(col, aureole);

    // Sample starField unconditionally before any per-pixel branch (WGSL derivative uniformity)
    const star = starField(dir);
    const nightVis = (1.0 - isDayOrSunset) * std.smoothstep(0.04, 0.24, dir.y);
    const starTint = std.mix(d.vec3f(0.82, 0.90, 1.0), d.vec3f(1.0, 0.92, 0.78), star.seed.y);
    const starBright = std.pow(star.seed.x, 4.0) * star.disc * nightVis * 0.85;
    col = std.add(col, std.mul(starBright, starTint));

    // Crisp full-resolution sun disc by day/sunset or luminous silver moon disc at night (behind clouds)
    const discIntensity = std.mix(d.f32(1.8), d.f32(12.0), isDayOrSunset);
    col = std.add(col, environment.sunDisc(dir, discIntensity));

    // Slowly drifting full-res cirrus wisps + sculpted coastal cumulus clouds
    if (dir.y > 0.006) {
      const t = timeUniform.$;
      const denom = dir.y + 0.19;
      const drift = d.vec2f(t * 0.011, t * 0.0052);
      const uv = std.sub(d.vec2f(dir.x / denom, dir.z / denom), drift);

      const warp = d.vec2f(
        perlin2d.sample(std.mul(0.42, uv)) * 0.44,
        perlin2d.sample(std.add(std.mul(0.42, uv), d.vec2f(5.2, -3.8))) * 0.44,
      );

      // 1) Delicate high-altitude cirrus veils drifting faster aloft
      const cirrusUv = d.vec2f(
        uv.x * 1.15 + uv.y * 0.42 - t * 0.006 + warp.x * 0.55,
        uv.y * 0.34 + warp.y * 0.35,
      );
      const cirrusMask =
        std.smoothstep(0.55, 0.78, smoothFbm(cirrusUv)) * 0.34 * std.smoothstep(0.05, 0.28, dir.y);

      // 2) Sculpted coastal cumulus puffs with directional self-shadowing & Mie silver-lining rim
      const cumUv = std.add(std.mul(0.80, std.add(uv, std.mul(0.62, warp))), d.vec2f(1.8, -2.1));
      const dBase = smoothFbm(cumUv) + std.smoothstep(0.30, 0.04, dir.y) * 0.09;
      const coverage = std.smoothstep(0.54, 0.67, dBase);

      const sunShift = d.vec2f(sunDir.x * 0.15, sunDir.z * 0.15);
      const dSun = smoothFbm(std.add(cumUv, sunShift)) + std.smoothstep(0.30, 0.04, dir.y) * 0.09;
      const litFactor = std.saturate(0.40 + (dBase - dSun) * 4.6 + sunAmt * 0.28);

      const cLit = std.mix(std.mix(NIGHT_CLOUD_LIT, GOLD_CLOUD_LIT, goldFactor), DAY_CLOUD_LIT, dayFactor);
      const cShad = std.mix(std.mix(NIGHT_CLOUD_SHADOW, GOLD_CLOUD_SHADOW, goldFactor), DAY_CLOUD_SHADOW, dayFactor);
      const cloudCol = std.mix(cShad, std.mul(1.24, cLit), litFactor);
      const silverLining = std.mul(
        std.pow(sunAmt, 7.0) * 0.48 * coverage * (1.0 - coverage * 0.52),
        glowTint,
      );

      const horizonFade = std.smoothstep(0.008, 0.11, dir.y);
      col = std.mix(col, std.mul(1.08, cLit), cirrusMask * horizonFade);
      col = std.mix(col, std.add(cloudCol, silverLining), coverage * horizonFade * 0.94);
    }

    // Silky coastal marine-mist horizon veil connecting sea-mist cleanly into the lower sky
    const mistBand = std.exp(-std.abs(dir.y) * 11.5);
    col = std.mix(col, horizonCol, mistBand * 0.54);

    return col;
  };
}
