import { srgbToLinear } from '@typegpu/color';
import { cameras, shading } from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std } from 'typegpu';

// Horizon sky radiance per time of day (matches DAY/GOLD/NIGHT_HORIZON in sky.ts)
const HAZE_DAY = srgbToLinear(d.vec3f(0.76, 0.89, 0.97));
const HAZE_GOLD = srgbToLinear(d.vec3f(0.95, 0.62, 0.36));
const HAZE_NIGHT = srgbToLinear(d.vec3f(0.044, 0.078, 0.155));

// Coastal sea-mist & atmospheric perspective palettes across every hour of the day
export const MIST_DAY = srgbToLinear(d.vec3f(0.74, 0.85, 0.93));
export const MIST_GOLD = srgbToLinear(d.vec3f(0.92, 0.68, 0.46));
export const MIST_NIGHT = srgbToLinear(d.vec3f(0.055, 0.095, 0.175));

// Cool coastal sky-fill tint for cloud-shadowed ground & water so shadows stay luminous blue-teal
export const CLOUD_SHADOW_TINT_DAY = srgbToLinear(d.vec3f(0.62, 0.72, 0.84));
export const CLOUD_SHADOW_TINT_GOLD = srgbToLinear(d.vec3f(0.56, 0.56, 0.68));
export const CLOUD_SHADOW_TINT_NIGHT = srgbToLinear(d.vec3f(0.72, 0.78, 0.88));

/**
 * Shared drifting cumulus cloud-shadow field (0 = crisp sunlight, 1 = cool cloud shadow).
 * Moves smoothly along the prevailing Atlantic coastal breeze in lockstep with the drifting sky clouds.
 */
export const cloudShadowAt = (xz: d.v2f, time: number) => {
  'use gpu';
  const windDrift = d.vec2f(time * 2.4, time * 1.15);
  const p = std.mul(0.0135, std.sub(xz, windDrift));
  const w = perlin2d.sample(std.mul(0.55, p)) * 0.48;
  const wp = std.add(p, d.vec2f(w, -w * 0.85));
  const n1 = perlin2d.sample(wp) * 0.5 + 0.5;
  const n2 = perlin2d.sample(std.add(std.mul(2.15, wp), d.vec2f(9.2, 5.4))) * 0.5 + 0.5;
  const density = n1 * 0.68 + n2 * 0.32;
  return std.smoothstep(0.48, 0.72, density);
};

/**
 * Applies drifting cloud-shadow darkening with realistic cool sky-bounce color shift.
 */
export const applyCloudShadow = (
  lit: d.v3f,
  shadowAmt: number,
  sunElev: number,
  isDay: number,
) => {
  'use gpu';
  const goldF = std.smoothstep(-0.02, 0.14, sunElev) * isDay;
  const dayF = std.smoothstep(0.08, 0.36, sunElev) * isDay;
  const tint = std.mix(
    std.mix(CLOUD_SHADOW_TINT_NIGHT, CLOUD_SHADOW_TINT_GOLD, goldF),
    CLOUD_SHADOW_TINT_DAY,
    dayF,
  );
  // Clouds cast crisp, readable contrast during sunlit hours and subtle modulation at night
  const strength = (0.14 + isDay * 0.34) * shadowAmt;
  const shadowed = std.mul(lit, std.mix(d.vec3f(1.0), tint, strength));
  return shadowed;
};

/**
 * Computes luminous coastal sea-mist color for any sun hour with warm Mie sun-scattering.
 */
export const coastalMistColor = (
  sunDir: d.v3f,
  sunCol: d.v3f,
  sunInt: number,
  viewDir: d.v3f,
) => {
  'use gpu';
  const isDay = std.smoothstep(0.28, 0.55, sunInt);
  const sunElev = sunDir.y;
  const goldF = std.smoothstep(-0.02, 0.14, sunElev) * isDay;
  const dayF = std.smoothstep(0.08, 0.36, sunElev) * isDay;

  let mistCol = std.mix(std.mix(MIST_NIGHT, MIST_GOLD, goldF), MIST_DAY, dayF);

  // Luminous coastal Mie forward-scattering when looking toward the sun (or soft moon glow at night)
  const sunLook = std.pow(std.saturate(std.dot(std.mul(-1, viewDir), sunDir)), 4.5);
  const lowSun = (1.0 - std.smoothstep(0.18, 0.52, sunElev)) * isDay;
  const scatter = sunLook * (0.24 + lowSun * 0.42 + (1.0 - isDay) * 0.10);
  mistCol = std.add(mistCol, std.mul(scatter, sunCol));
  return mistCol;
};

/**
 * Height-stratified, drifting patchy coastal sea-mist (visible and atmospheric at ANY sun hour).
 * Hugs the low estuary creeks, sandbars, shipwreck hull, and cliff bases while leaving
 * high headlands and masts crisp above the marine layer.
 */
export const coastalMistFactor = (
  worldPos: d.v3f,
  tideY: number,
  dist: number,
  time: number,
  sunElev: number,
  isDay: number,
) => {
  'use gpu';
  const heightAboveSea = std.max(d.f32(0), worldPos.y - tideY);
  const lowSun = (1.0 - std.smoothstep(0.16, 0.48, sunElev)) * isDay;
  const nightBoost = 1.0 - isDay;

  // Two-layer drifting sea-fret banks sweeping lazily across the creeks and flats
  const t1 = time * 0.048;
  const t2 = time * 0.026;
  const xz = worldPos.xz;
  const driftA =
    perlin2d.sample(std.add(std.mul(0.024, xz), d.vec2f(-t1 * 1.15, -t1 * 0.48))) * 0.5 + 0.5;
  const driftB =
    perlin2d.sample(std.add(std.mul(0.058, xz), d.vec2f(-t2 * 1.4 + 6.1, t2 * 0.7 - 3.3))) * 0.5 + 0.5;
  const patch = std.smoothstep(0.18, 0.88, driftA * 0.64 + driftB * 0.36);

  // Low marine mist layer hugging y = 0..5.0 m above the tide; clear in daytime foreground/midground, richer at golden hour & night
  const dayClear = std.smoothstep(0.18, 0.42, sunElev) * isDay;
  const lowBand = std.exp(-heightAboveSea * 0.34);
  const nearStart = std.mix(d.f32(10.0), d.f32(42.0), dayClear);
  const nearEnd = std.mix(d.f32(48.0), d.f32(130.0), dayClear);
  const nearClear = std.smoothstep(nearStart, nearEnd, dist);
  const midReach = 1.0 - std.smoothstep(220.0, 520.0, dist) * 0.15;

  // Crisp clear daytime air (~0.15 low mist), richer coastal sea-fret at golden hour (~0.64) and night (~0.60)
  const baseDensity = std.mix(d.f32(0.50), d.f32(0.15), dayClear) + lowSun * 0.18 + nightBoost * 0.10;
  const lowMist = baseDensity * lowBand * nearClear * midReach * (0.58 + patch * 0.56);

  // Distance haze is no longer here: aerialAir applies it with physical extinction to every surface
  return std.saturate(lowMist);
};

// ---------------------------------------------------------------------------------------------
// Physically based aerial perspective
//
// Beer-Lambert extinction through an exponential atmosphere with spectral Rayleigh coefficients
// (Bucholtz 1995: 5.8, 13.5, 33.1 e-6 per m) and grey marine Mie aerosol. Blue light is lost
// first, so distance turns blue-grey on its own. The light the air adds is the sky's own radiance
// at the horizon in that direction, so a distant headland fades into exactly the sky behind it,
// warm toward a low sun and dark at night. The scene is compressed (headlands sit ~0.5 km away
// but read as several km), so the coefficients are scaled up by HAZE_SCALE.
// ---------------------------------------------------------------------------------------------

const HAZE_SCALE = 30.0;
const BETA_RAYLEIGH = d.vec3f(5.8e-6 * HAZE_SCALE, 13.5e-6 * HAZE_SCALE, 33.1e-6 * HAZE_SCALE);
const BETA_MIE = 2.6e-5 * HAZE_SCALE; // salty marine boundary-layer aerosol, grey
const H_RAYLEIGH = 8000.0;
const H_MIE = 600.0;

/** Optical depth factor of an exponential layer of scale height h along a ray from y0 to y1 over length len. */
const layerDepth = (y0: number, y1: number, len: number, h: number) => {
  'use gpu';
  const a = std.exp(-std.max(y0, d.f32(0)) / h);
  const b = std.exp(-std.max(y1, d.f32(0)) / h);
  const dy = y1 - y0;
  // Analytic integral of exp(-y/h) along a straight ray; falls back to the midpoint value when level
  const sloped = (h * (a - b)) / std.select(dy, d.f32(0.001), std.abs(dy) < 0.001);
  return std.select(sloped, (a + b) * 0.5, std.abs(dy) < 0.05) * len;
};

/**
 * Sky radiance near the horizon in direction `dir` (camera to point). Same palette and sun glow as
 * the sky backdrop, without clouds, so haze matches the sky it fades into.
 */
export const horizonSkyRadiance = (dir: d.v3f) => {
  'use gpu';
  const s = shading.settings();
  const sunDir = std.normalize(s.sunDirection);
  const isDay = std.smoothstep(0.28, 0.55, s.sunIntensity);
  const goldF = std.smoothstep(-0.02, 0.14, sunDir.y) * isDay;
  const dayF = std.smoothstep(0.08, 0.36, sunDir.y) * isDay;
  const horizonCol = std.mix(std.mix(HAZE_NIGHT, HAZE_GOLD, goldF), HAZE_DAY, dayF);
  const sunAmt = std.saturate(std.dot(dir, sunDir));
  const glowTint = std.mix(d.vec3f(0.42, 0.60, 0.92), s.sunColor, isDay);
  // Mie forward lobe: hazier and warmer looking toward the sun, strongest when it is low
  const lowSun = 1.0 - dayF * 0.62;
  const glow = std.pow(sunAmt, 10.0) * 0.16 * isDay + std.pow(sunAmt, 2.5) * goldF * lowSun * 0.42;
  return std.add(horizonCol, std.mul(glow, glowTint));
};

/** What the air between the eye and `position` does to its light: c * through + added. */
export const aerialAir = (position: d.v3f) => {
  'use gpu';
  const eye = cameras.current.$.position;
  const ray = std.sub(position, eye);
  const len = std.length(ray);
  const dir = std.div(ray, std.max(len, 0.001));
  const dR = layerDepth(eye.y, position.y, len, H_RAYLEIGH);
  const dM = layerDepth(eye.y, position.y, len, H_MIE);
  const tau = std.add(std.mul(dR, BETA_RAYLEIGH), d.vec3f(dM * BETA_MIE));
  const through = std.exp(std.mul(-1.0, tau));
  const added = std.mul(horizonSkyRadiance(dir), std.sub(d.vec3f(1.0), through));
  return shading.Air({ added, through });
};

/** Applies aerial perspective to an already lit colour (for shaders that light themselves). */
export const applyAerial = (lit: d.v3f, position: d.v3f) => {
  'use gpu';
  const air = aerialAir(position);
  return std.add(std.mul(lit, air.through), air.added);
};

/** Shared single-target fragment output struct used by custom shaded passes. */
export const ShadedColor = d.struct({
  color: d.vec4f,
});

/** Applies cloud shadows, coastal sea-mist, and aerial perspective in one pass. */
export const finishAtmosphere = (
  lit: d.v3f,
  worldPos: d.v3f,
  viewDir: d.v3f,
  sunDir: d.v3f,
  sunCol: d.v3f,
  sunInt: number,
  cloudShad: number,
  mistAmt: number,
) => {
  'use gpu';
  const isDay = std.smoothstep(0.28, 0.55, sunInt);
  let out = applyCloudShadow(lit, cloudShad, sunDir.y, isDay);
  out = std.mix(out, coastalMistColor(sunDir, sunCol, sunInt, viewDir), mistAmt);
  return applyAerial(out, worldPos);
};

/** Fog hook for the lighting, so every surface shaded by shading.shade gets the same haze. */
export const aerialFog = (point: shading.Point) => {
  'use gpu';
  return aerialAir(point.position);
};
