import {
  ao,
  bloom,
  cameras,
  clock,
  environment,
  finish,
  lighting,
  meshPool,
  particles,
  passes,
  pipelines,
  shading,
  taa,
  targets,
  tone,
  type Frame,
  type Surface,
} from '@typegpu/kit';
import { perlin2d } from '@typegpu/noise';
import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import { buildWorldPropsLayout } from '../sim/colliders.ts';
import { CpuEstuaryField, HALF_WORLD } from '../sim/estuary-field.ts';
import { EstuaryGame, type GameMode } from '../sim/game.ts';
import { AmphibiousRover, type VehicleInput } from '../sim/vehicle.ts';
import { createEstuaryRender } from './estuary-render.ts';
import { createGrassBlades } from './grass-blades.ts';
import { createCoastalFlora } from './grass-flora.ts';
import { createCoastalProps } from './props.ts';
import { createCoastalShrubs } from './coastal-shrubs.ts';
import { createRoverVisual } from './rover.ts';
import { createSeabirds } from './seabirds.ts';
import { createShipwreck } from './shipwreck.ts';
import { aerialFog, MIST_DAY, MIST_GOLD, MIST_NIGHT } from './atmosphere.ts';
import { coastalSky, createCoastalSkyBackdrop } from './sky.ts';
import { createWaterMudSim, type SimDebugMode } from './water-mud-sim.ts';

export type QualityTier = 'high' | 'ultra';

const CAMERA_FOV = 0.9;
// World metres one pixel spans at 1 m distance, times the screen height in pixels
const BLADE_PIXEL_SPAN = 2 * Math.tan(CAMERA_FOV / 2);
export type CameraMode = 'chase' | 'wheel' | 'scout';

export interface SceneSettings {
  tier: QualityTier;
  sunHour: number; // 15.8 = crisp late-afternoon coastal raking light
  tideSpeed: number;
  mudSoftness: number;
  waterDrag: number;
  debugMode: SimDebugMode;
  gameMode: GameMode;
  shadows: boolean;
  occlusion: boolean;
  taa: boolean;
  bloom: boolean;
  grassBlades: boolean;
}

const coastalGrade = (color: d.v3f, _uv: d.v2f) => {
  'use gpu';
  // Crisp sunlit coastal color grade: preserve rich blues/greens/yellows with clean contrast
  const lum = tone.luminance(color);
  // Subtle natural saturation lift so sunlit coastal sky, turquoise water, and yellow rover read photographically
  const sat = std.mix(d.vec3f(lum), color, d.f32(1.05));
  // Subtle cool-shadow / warm-sunlight split tone
  const lMask = std.saturate(lum * 1.5);
  const split = std.mul(sat, std.mix(d.vec3f(0.96, 0.99, 1.03), d.vec3f(1.03, 1.01, 0.97), lMask));
  return std.saturate(split);
};

export async function createEstuaryScene(
  root: TgpuRoot,
  surface: Surface,
  settings: SceneSettings,
  onBeaconTag: () => void,
  onImpact: (impulse: number) => void,
) {
  const seed = 1337;
  const field = new CpuEstuaryField(seed);
  const layout = buildWorldPropsLayout(field.beacons, seed);
  const rover = new AmphibiousRover(field);
  const game = new EstuaryGame(field);

  const timeUniform = root.createUniform(d.f32, 0);
  const noiseCache = perlin2d.staticCache({ root, size: d.vec2u(64, 64) });
  const pool = meshPool.create(root, {
    capacity: 64,
    vertices: 220_000,
    indices: 520_000,
    anisotropy: 4,
  });

  // Camera starts behind-left of the yellow 6x6 rover matching the exact reference composition:
  // rover in lower-center wading right-forward, saltmarsh islands left, shipwreck dead-center,
  // beacons + sandbar spit + timber slipway + marram dunes on the right, green headlands far-left.
  const view = cameras.orbit(root, {
    size: surface,
    target: [rover.x - 1.2, rover.y + 1.4, rover.z + 2.5],
    distance: 11.2,
    yaw: rover.yaw + Math.PI + 0.36,
    pitch: 0.22,
    fov: CAMERA_FOV,
    near: 0.25,
    far: 1800,
    pitchRange: [0.06, 1.32],
    distanceRange: [4.5, 95],
    floor: (x, z) => {
      const clampedX = Math.max(-HALF_WORLD, Math.min(HALF_WORLD, x));
      const clampedZ = Math.max(-HALF_WORLD, Math.min(HALF_WORLD, z));
      const s = field.sample(clampedX, clampedZ, {
        bedY: 0,
        waterY: 0,
        waterDepth: 0,
        moisture: 0,
        rutDepth: 0,
        flowX: 0,
        flowZ: 0,
        onSlipway: false,
        grassDensity: 0,
      });
      return Math.max(s.bedY, s.waterY) + 0.8;
    },
    damping: 10,
  });

  // Environment sky (baked 512px time-of-day coastal sky; intensity = 1.0 at midday so sky & clouds stay bright & vivid)
  const sky = environment.create(root, { size: 512, settings: { intensity: 1.0, blur: 0.01 } });

  const early = targets.create(root, surface, {
    depth: { format: 'depth32float', scale: 0.5, sampled: true },
  });
  const prepass = passes.create(root, early, { depth: passes.depth }).pipe(view.inject());
  const occlusion = ao.create(root, view, {
    depth: () => early.textures.depth,
    temporal: true,
    settings: { radius: 1.8, power: 2.2 },
    enabled: () => settings.occlusion,
  });

  const ambientLight = (material: shading.Material, point: shading.Point) => {
    'use gpu';
    const occ = ao.at(point.position);
    return std.add(
      environment.occluded(material, point, occ),
      std.mul(occ, shading.hemisphere(material, point)),
    );
  };

  const light = lighting.create(root, {
    shading: { ambient: tgpu.fn(ambientLight).pipe(sky.inject()), fog: aerialFog },
    shadow: {
      eye: view,
      cascades: 3,
      far: 160,
      filter: 9,
      enabled: () => settings.shadows,
    },
  });

  const daylightSource = sky.add(
    tgpu.fn(coastalSky).pipe(light.inject()).pipe(noiseCache.inject()),
  );

  let skyNeedsBake = true;
  // Live sea-mist particle tint synchronized with sun hour (zero frame allocations)
  const mistRgb: [number, number, number] = [0.84, 0.91, 0.96];
  const applySun = (hour: number) => {
    const sunDir = environment.sunAt(hour, 0.86, 0.25); // North Atlantic / Cornish coast
    const sunElev = sunDir[1];
    const vis = environment.sunShown(sunDir);
    const rawCol = environment.sunColor(sunDir);

    // Smooth day / golden-hour / serene moonlit-night lighting curve
    const dayT = Math.max(0, Math.min(1, (sunElev - 0.06) / 0.34));
    const duskT = Math.max(0, Math.min(1, (sunElev + 0.04) / 0.16));

    // When the sun sets (vis -> 0), transition smoothly to soft cool silver-blue moonlight
    const isNight = vis < 0.15;
    const moonDir: [number, number, number] = [-0.42, 0.54, 0.73];
    const activeDir: [number, number, number] = isNight ? moonDir : sunDir;
    const activeCol: [number, number, number] = isNight
      ? [0.46, 0.62, 0.92]
      : [rawCol[0] * vis, rawCol[1] * vis, rawCol[2] * vis];

    const sunIntensity = isNight ? 0.26 : (0.36 + duskT * 1.50 + dayT * 1.10) * vis;
    const skyIntensity = isNight ? 0.55 : 0.56 + duskT * 0.19 + dayT * 0.28;
    const exposure = isNight ? 1.08 : 1.10 - duskT * 0.10 - dayT * 0.11;

    const g = duskT * (1 - dayT);
    const skyTop: [number, number, number] = isNight
      ? [0.010, 0.018, 0.044]
      : [
          0.075 * dayT + 0.06 * g + 0.012 * (1 - duskT),
          0.145 * dayT + 0.085 * g + 0.020 * (1 - duskT),
          0.255 * dayT + 0.16 * g + 0.048 * (1 - duskT),
        ];
    const skyBottom: [number, number, number] = isNight
      ? [0.007, 0.011, 0.022]
      : [
          0.085 * dayT + 0.07 * g + 0.009 * (1 - duskT),
          0.078 * dayT + 0.055 * g + 0.012 * (1 - duskT),
          0.062 * dayT + 0.042 * g + 0.022 * (1 - duskT),
        ];

    if (isNight) {
      mistRgb[0] = 0.22;
      mistRgb[1] = 0.30;
      mistRgb[2] = 0.44;
    } else {
      mistRgb[0] = 0.82 * dayT + 0.98 * g + 0.34 * (1 - duskT);
      mistRgb[1] = 0.90 * dayT + 0.74 * g + 0.38 * (1 - duskT);
      mistRgb[2] = 0.96 * dayT + 0.54 * g + 0.48 * (1 - duskT);
    }

    light.settings.patch({
      sunDirection: activeDir,
      sunColor: activeCol,
      sunIntensity,
      skyTop,
      skyBottom,
    });
    sky.settings.patch({ intensity: skyIntensity });
    final.settings.patch({ exposure });
    skyNeedsBake = true;
  };

  // Screen targets, TAA, bloom, and final tone-mapped output
  const screen = targets.create(root, surface, {
    hdr: { format: 'rgba16float', sampled: true },
    depth: { format: 'depth24plus', sampled: true },
  });
  const aa = taa.create(root, {
    source: () => screen.textures.hdr,
    depth: () => screen.textures.depth,
    camera: view,
  });
  const scene = passes
    .create(
      root,
      screen,
      { hdr: passes.color, depth: passes.depth },
      { jitter: aa.jitter, shared: { ao: occlusion.part } },
    )
    .pipe(view.inject())
    .beneath(light.inject());

  // Soft particles sample scene depth while depth-testing against it, so they use read-only depthTest
  const fxPass = passes
    .create(
      root,
      screen,
      { hdr: passes.color, depth: passes.depthTest },
      { jitter: aa.jitter },
    )
    .pipe(view.inject())
    .beneath(light.inject());

  const glow = bloom.create(root, {
    source: aa,
    settings: { threshold: 1.85, knee: 0.45, spread: 0.9 },
  });
  const final = finish.create(root, {
    format: surface.format,
    source: aa,
    glow,
    tone: tone.neutral,
    grade: coastalGrade,
    settings: { exposure: 0.86, vignette: 0.18, glowIntensity: 0.06 },
  });
  applySun(settings.sunHour);

  // Coupled GPU shallow-water + mud + silt simulation
  const waterMudSim = createWaterMudSim(root, seed);
  const estuaryRender = createEstuaryRender(root, waterMudSim, sky, noiseCache);
  const roverVis = await createRoverVisual(root, pool);
  const props = createCoastalProps(root, pool, field.beacons, layout, timeUniform, noiseCache, waterMudSim, seed);
  const flora = createCoastalFlora(root, waterMudSim, noiseCache, seed);
  const blades = createGrassBlades(root, flora, noiseCache, view, light, settings.tier);
  const shrubs = createCoastalShrubs(root, noiseCache, light, seed);
  const shipwreck = createShipwreck(root, pool, layout.shipwreck, noiseCache);
  const seabirds = createSeabirds(root, pool, timeUniform);

  // Realistic frothy water spray mist, fine droplets & mud clods (organic Perlin breakup, zero snowflake polygons!)
  const simClock = clock.fixedStep({ step: 1 / 60 });
  const spray = particles.create(root, view, {
    capacity: 3600,
    step: simClock.step,
    blend: 'over',
    settings: { gravity: [0, -10.8, 0], drag: 1.35 },
    soft: { depth: () => screen.textures.depth, reach: 0.28 },
    shade: tgpu
      .fn((particle: d.Infer<typeof particles.Particle>, local: d.v2f) => {
        'use gpu';
        const r2 = std.dot(local, local);
        if (r2 >= 1.0) {
          return d.vec4f(0);
        }
        // Soft asymmetric organic water mist & fine droplets using 2D Perlin noise (never radial sin/cos stars!)
        const nUv = std.add(
          std.mul(2.1, local),
          d.vec2f(particle.seed * 23.7, particle.seed * 13.1),
        );
        const n = perlin2d.sample(nUv) * 0.5 + 0.5;
        const radial = std.pow(1.0 - r2, 1.55);
        const wisp = std.smoothstep(0.14, 0.78, radial * (0.62 + n * 0.72));
        const ageT = particle.age / std.max(particle.life, 0.01);
        const fadeIn = std.smoothstep(0.0, 0.12, ageT);
        const fadeOut = 1.0 - std.smoothstep(0.35, 1.0, ageT);
        const alpha = std.saturate(wisp * particle.color.w * fadeIn * fadeOut);
        // Dynamically light spray/mud droplets from live sun/moon settings so splashes never glow white at night!
        const sSet = shading.settings();
        const isDayP = std.smoothstep(0.28, 0.55, sSet.sunIntensity);
        const sunElP = std.normalize(sSet.sunDirection).y;
        const goldP = std.smoothstep(-0.02, 0.14, sunElP) * isDayP;
        const dayP = std.smoothstep(0.08, 0.36, sunElP) * isDayP;
        const sprayLight = std.mix(
          std.mix(d.vec3f(0.14, 0.20, 0.32), d.vec3f(1.05, 0.78, 0.55), goldP),
          d.vec3f(1.0, 1.0, 1.0),
          dayP,
        );
        const litRgb = std.mul(particle.color.xyz, sprayLight);
        return d.vec4f(std.mul(alpha, litRgb), alpha);
      })
      .pipe(noiseCache.inject())
      .pipe(light.inject()),
  });

  // Volumetric low-lying coastal sea-mist veils drifting lazily over creeks, sandbars & shipwreck hull.
  // Dynamically lit on the GPU from live sun settings so they adapt immediately from noon to golden hour to night!
  const seaMist = particles.create(root, view, {
    capacity: 120,
    step: simClock.step,
    blend: 'over',
    settings: { gravity: [0, 0.008, 0], drag: 0.16 },
    soft: { depth: () => screen.textures.depth, reach: 3.2 },
    shade: tgpu
      .fn((particle: d.Infer<typeof particles.Particle>, local: d.v2f) => {
        'use gpu';
        const r2 = std.dot(local, local);
        if (r2 >= 1.0) {
          return d.vec4f(0);
        }
        // Wide, silky horizontal sea-fret bank (soft bottom & top, never circular smoke balls!)
        const vertFade = std.exp(-local.y * local.y * 4.2);
        const horizFade = std.pow(std.saturate(1.0 - local.x * local.x), 1.8);
        const stretched = d.vec2f(local.x * 1.15, local.y * 2.4);
        const n1 =
          perlin2d.sample(
            std.add(std.mul(1.25, stretched), d.vec2f(particle.seed * 17.3 + particle.age * 0.07, particle.seed * 9.7)),
          ) *
            0.5 +
          0.5;
        const n2 =
          perlin2d.sample(
            std.add(std.mul(2.6, stretched), d.vec2f(-particle.age * 0.09 + particle.seed * 7.1, particle.seed * 13.3)),
          ) *
            0.5 +
          0.5;
        const wisp = std.smoothstep(0.06, 0.78, vertFade * horizFade * (0.55 + n1 * 0.50 + n2 * 0.35));

        const ageT = particle.age / std.max(particle.life, 0.01);
        const fadeIn = std.smoothstep(0.0, 0.035, ageT);
        const fadeOut = 1.0 - std.smoothstep(0.55, 1.0, ageT);

        // Live time-of-day coastal mist lighting
        const sSet = shading.settings();
        const isDayM = std.smoothstep(0.28, 0.55, sSet.sunIntensity);
        const sunElM = std.normalize(sSet.sunDirection).y;
        const goldM = std.smoothstep(-0.02, 0.14, sunElM) * isDayM;
        const dayM = std.smoothstep(0.08, 0.36, sunElM) * isDayM;
        const mistCol = std.mix(std.mix(MIST_NIGHT, MIST_GOLD, goldM), MIST_DAY, dayM);
        // Keep golden hour & night atmospheric while clearing daytime foreground/midground haze
        const mistDayScale = std.mix(d.f32(0.88), d.f32(0.24), dayM);
        const alpha = std.saturate(wisp * particle.color.w * fadeIn * fadeOut * mistDayScale);
        return d.vec4f(std.mul(alpha, mistCol), alpha);
      })
      .pipe(noiseCache.inject())
      .pipe(light.inject()),
  });

  // Sunlit dry-sand dust wake: soft, airy champagne-sand wisps kicked up behind wheels on dry/damp sand
  const sandDust = particles.create(root, view, {
    capacity: 1400,
    step: simClock.step,
    blend: 'over',
    settings: { gravity: [0, -0.85, 0], drag: 2.5 },
    soft: { depth: () => screen.textures.depth, reach: 0.58 },
    update: (p: d.Infer<typeof particles.Particle>, dt: number) => {
      'use gpu';
      let next = particles.Particle(p);
      next.size = p.size * (1.0 + 0.55 * dt);
      next.velocity.x += 0.35 * dt;
      next.velocity.z += 0.14 * dt;
      return next;
    },
    shade: tgpu
      .fn((particle: d.Infer<typeof particles.Particle>, local: d.v2f) => {
        'use gpu';
        const r2 = std.dot(local, local);
        if (r2 >= 1.0) {
          return d.vec4f(0);
        }
        const ageT = particle.age / std.max(particle.life, 0.01);
        const nUv1 = std.add(
          std.mul(1.65, local),
          d.vec2f(particle.seed * 19.3 + particle.age * 0.25, particle.seed * 11.7 - particle.age * 0.18),
        );
        const nUv2 = std.add(
          std.mul(3.4, local),
          d.vec2f(-particle.age * 0.32 + particle.seed * 7.9, particle.seed * 23.1),
        );
        const n1 = perlin2d.sample(nUv1) * 0.5 + 0.5;
        const n2 = perlin2d.sample(nUv2) * 0.5 + 0.5;
        const radial = std.pow(1.0 - r2, 1.85);
        const wisp = std.smoothstep(0.12, 0.84, radial * (0.48 + n1 * 0.52 + n2 * 0.28));
        const fadeIn = std.smoothstep(0.0, 0.14, ageT);
        const fadeOut = 1.0 - std.smoothstep(0.24, 1.0, ageT);
        const alpha = std.saturate(wisp * particle.color.w * fadeIn * fadeOut);

        // Lit by live sun/moon settings so dry-sand wisps glow warmly in daylight and dim naturally at dusk/night
        const sSet = shading.settings();
        const isDayD = std.smoothstep(0.28, 0.55, sSet.sunIntensity);
        const sunElD = std.normalize(sSet.sunDirection).y;
        const goldD = std.smoothstep(-0.02, 0.14, sunElD) * isDayD;
        const dayD = std.smoothstep(0.08, 0.36, sunElD) * isDayD;
        const sunScale = std.clamp(sSet.sunIntensity * 0.34, d.f32(0.16), d.f32(1.12));
        const dustLight = std.mul(
          sunScale,
          std.mix(
            std.mix(d.vec3f(0.18, 0.24, 0.36), d.vec3f(1.12, 0.80, 0.52), goldD),
            d.vec3f(1.04, 1.01, 0.95),
            dayD,
          ),
        );
        const litRgb = std.mul(particle.color.xyz, dustLight);
        return d.vec4f(std.mul(alpha, litRgb), alpha);
      })
      .pipe(noiseCache.inject())
      .pipe(light.inject()),
  });

  // Register drawings with prepass, shadow cascades, and main scene pass
  const prepassDrawn = [
    prepass.add(estuaryRender.terrainDrawing),
    prepass.add(roverVis.renderer),
    prepass.add(props.staticRenderer),
    prepass.add(props.slipwayRenderer),
    prepass.add(props.boulderRenderer),
    prepass.add(shipwreck.hullRenderer),
    prepass.add(shipwreck.cabinRenderer),
    prepass.add(shipwreck.partsRenderer),
    prepass.add(shrubs.drawing),
  ];
  const shadowCasters = [
    light.shadow.add(roverVis.renderer),
    light.shadow.add(props.staticRenderer),
    light.shadow.add(props.slipwayRenderer),
    light.shadow.add(props.boulderRenderer),
    light.shadow.add(shipwreck.hullRenderer),
    light.shadow.add(shipwreck.cabinRenderer),
    light.shadow.add(shipwreck.partsRenderer),
    light.shadow.add(shrubs.drawing),
  ];
  const skyBackdrop = environment.background(
    tgpu.fn(createCoastalSkyBackdrop(timeUniform)).pipe(sky.inject()).pipe(light.inject()).pipe(noiseCache.inject()),
    { label: 'coastal-sky-backdrop' },
  );

  const sceneDrawn = [
    scene.add(estuaryRender.terrainDrawing),
    scene.add(estuaryRender.horizonDrawing),
    scene.add(roverVis.renderer),
    scene.add(props.staticRenderer),
    scene.add(props.slipwayRenderer),
    scene.add(props.boulderRenderer),
    scene.add(flora.grassDrawing),
    scene.add(flora.tuftDrawing),
    scene.add(blades.nearDrawing),
    scene.add(blades.midDrawing),
    scene.add(shrubs.drawing),
    scene.add(shipwreck.hullRenderer),
    scene.add(shipwreck.cabinRenderer),
    scene.add(shipwreck.partsRenderer),
    scene.add(seabirds.renderer),
    scene.add(skyBackdrop),
    scene.add(estuaryRender.waterDrawing),
  ];
  const fxDrawn = [
    fxPass.add(seaMist.drawing),
    fxPass.add(sandDust.drawing),
    fxPass.add(spray.drawing),
  ];

  // Precompile every pipeline before lifting the curtain (zero mid-play stalls)
  await pipelines.compile([
    sky,
    waterMudSim,
    blades,
    prepass,
    occlusion,
    light,
    scene,
    fxPass,
    seaMist,
    sandDust,
    spray,
    aa,
    glow,
    final,
  ]);

  let cameraMode: CameraMode = 'chase';
  let userOrbitCooldown = 0;
  let simTime = 0;

  // Tactile camera micro-feedback state (zero per-frame allocations)
  const reducedMotion =
    typeof window !== 'undefined' &&
    window.matchMedia &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  let camJoltY = 0;
  let camJoltLat = 0;
  let camJoltPitch = 0;
  let prevSpeedMs = 0;
  let accelSmooth = 0;
  let mistSeeded = false;

  const seedInitialSeaMist = () => {
    // Rich layered coastal sea-mist blanket drifting around the shipwreck hull, marsh creeks, slipway & open bay
    const anchors: ReadonlyArray<readonly [number, number, number]> = [
      [-6, 10, 14.0],
      [-2, 16, 15.5],
      [6, 14, 13.5],
      [-14, 8, 13.0],
      [14, 6, 13.5],
      [-18, 22, 16.0],
      [12, 24, 15.0],
      [-4, 30, 16.5],
      [-26, 14, 17.5],
      [24, 18, 16.0],
      [-12, 42, 18.0],
      [16, 40, 17.5],
      [-32, 34, 19.0],
      [28, 34, 18.0],
      [0, 56, 20.0],
      [-22, -2, 14.5],
      [20, -4, 14.0],
    ];
    for (let i = 0; i < anchors.length; i++) {
      const [ax, az, sz] = anchors[i];
      seaMist.burst({
        count: 2,
        position: [ax, field.tideY + 1.05 + (i % 3) * 0.45, az],
        area: [18, 1.1, 18],
        velocity: [1.2 + (i % 3) * 0.25, 0.01, 0.45 + (i % 2) * 0.2],
        scatter: 0.25,
        color: [1, 1, 1, 0.27 + (i % 3) * 0.04],
        size: sz,
        life: 8.5,
      });
    }
    mistSeeded = true;
  };

  const applySettings = () => {
    aa.enable(settings.taa);
    final.settings.patch({ glowIntensity: settings.bloom ? 0.07 : 0 });
    field.tideSpeed = settings.tideSpeed;
    rover.mudSoftness = settings.mudSoftness;
    rover.waterDragScale = settings.waterDrag;
    game.mode = settings.gameMode;
    flora.setBladeMix(settings.grassBlades);
    blades.setTier(settings.tier);
  };
  applySettings();

  const rebakeCadence = clock.cadence({ hz: 10 });
  const eyeScratch: [number, number, number] = [0, 0, 0];
  const driftSampleScratch = {
    bedY: 0,
    waterY: 0,
    waterDepth: 0,
    moisture: 0,
    rutDepth: 0,
    flowX: 0,
    flowZ: 0,
    onSlipway: false,
    grassDensity: 0,
  };

  return {
    field,
    rover,
    game,
    view,
    applySun,
    applySettings,
    readGrassCounts: () => blades.readCounts(),

    setCameraMode(mode: CameraMode) {
      cameraMode = mode;
      userOrbitCooldown = 0;
    },

    getCameraMode(): CameraMode {
      return cameraMode;
    },

    notifyManualOrbit() {
      userOrbitCooldown = 2.5;
    },

    resetRun() {
      game.reset();
      rover.reset(field);
      waterMudSim.reset();
      roverVis.update(rover);
      view.goal.target[0] = rover.x - 1.2;
      view.goal.target[1] = rover.y + 1.4;
      view.goal.target[2] = rover.z + 2.5;
      view.goal.yaw = rover.yaw + Math.PI + 0.36;
      view.goal.pitch = 0.22;
      view.goal.distance = 11.2;
      view.jump();
    },

    record(frame: Frame, input: VehicleInput) {
      const dt = Math.min(0.05, frame.dt);
      simTime += dt;
      timeUniform.write(simTime);

      // Fixed-step 6x6 physics + solid collisions + deep-sea auto-reset
      const steps = simClock.update(dt);
      let impactMax = 0;
      for (let s = 0; s < steps; s++) {
        rover.step(simClock.step, input, field, layout.colliders, layout.boulders);
        impactMax = Math.max(impactMax, rover.telemetry.impactImpulse);
        const tagged = game.step(simClock.step, rover);
        if (tagged) onBeaconTag();
        if (rover.telemetry.needsAutoReset) {
          this.resetRun();
          break;
        }
      }
      if (impactMax > 0.12) {
        onImpact(impactMax);
        if (!reducedMotion) {
          const punch = Math.min(1.0, impactMax * 0.9);
          camJoltY += punch * 0.26;
          camJoltLat += (Math.random() - 0.5) * punch * 0.32;
          camJoltPitch += punch * 0.035;
        }
      }

      // Seed initial low coastal sea-mist ribbons on first frame + keep gentle mist banks drifting across the bay
      if (!mistSeeded) {
        seedInitialSeaMist();
      }
      if (steps > 0 && Math.random() < 0.16) {
        // Continuous lush coastal sea-mist drifting across the shipwreck, saltmarsh creeks, and open bay
        const angle = Math.random() * Math.PI * 2;
        const radius = 18 + Math.random() * 68;
        const mx = rover.x + Math.cos(angle) * radius;
        const mz = rover.z + Math.sin(angle) * radius;
        const clampedX = Math.max(-HALF_WORLD + 8, Math.min(HALF_WORLD - 8, mx));
        const clampedZ = Math.max(-HALF_WORLD + 8, Math.min(HALF_WORLD - 8, mz));
        const bedY = field.sample(clampedX, clampedZ, driftSampleScratch).bedY;
        if (bedY < field.tideY + 2.4) {
          seaMist.burst({
            count: 1,
            position: [clampedX, Math.max(field.tideY, bedY) + 0.85 + Math.random() * 1.4, clampedZ],
            area: [14, 0.9, 14],
            velocity: [1.15 + Math.random() * 0.65, 0.01, 0.48 + Math.random() * 0.35],
            scatter: 0.24,
            color: [1, 1, 1, 0.26 + Math.random() * 0.08],
            size: 13.0 + Math.random() * 6.5,
            life: 7.5 + Math.random() * 3.5,
          });
        }
      }

      // Emit wind-blown golden sand drift & subtle coastal sea-mist wisps skimming across the flats
      if (steps > 0 && Math.random() < 0.35) {
        const driftX = rover.x + (Math.random() - 0.5) * 44;
        const driftZ = rover.z + (Math.random() - 0.5) * 44;
        const groundY = Math.max(field.tideY, field.sample(driftX, driftZ, driftSampleScratch).bedY);
        const overWater = groundY <= field.tideY + 0.04;
        spray.burst({
          count: 1,
          position: [driftX, groundY + (overWater ? 0.35 : 0.14), driftZ],
          area: [1.2, 0.15, 1.2],
          velocity: [2.8 + Math.random() * 1.4, 0.08 + Math.random() * 0.12, 0.9 + Math.random() * 0.6],
          scatter: 0.35,
          color: overWater ? [mistRgb[0], mistRgb[1], mistRgb[2], 0.14] : [0.82, 0.74, 0.56, 0.15],
          size: overWater ? 0.65 : 0.28,
          life: 1.6,
        });
      }

      // Emit rich wheel water spray, backlit bow-wave sheets, dark mud clods, dune grass dust, and sinking bubbles
      if (steps > 0) {
        const speed = rover.telemetry.speedMs;
        if (rover.telemetry.sinking) {
          spray.burst({
            count: 5,
            position: [rover.x, Math.max(rover.y + 0.4, field.tideY - 0.1), rover.z],
            area: [1.1, 0.2, 1.8],
            velocity: [(Math.random() - 0.5) * 0.6, 1.2 + rover.telemetry.floodLevel, (Math.random() - 0.5) * 0.6],
            scatter: 0.7,
            color: [0.92, 0.96, 0.99, 0.75],
            size: 0.16,
            life: 0.7,
          });
        }

        // Dramatic backlit bow-wave V-spray sheets bursting off the front corners when plowing through water
        const frontDepth = Math.max(rover.wheels[0].waterDepth, rover.wheels[1].waterDepth);
        if (frontDepth > 0.04 && speed > 1.8) {
          const bowIntensity = Math.min(1.0, (speed - 1.5) / 7.0) * Math.min(1.0, frontDepth / 0.26);
          const fwdX = Math.sin(rover.yaw);
          const fwdZ = Math.cos(rover.yaw);
          const rightX = Math.cos(rover.yaw);
          const rightZ = -Math.sin(rover.yaw);
          for (let side = -1; side <= 1; side += 2) {
            const [bx, by, bz] = rover.localToWorld(side * 1.05, -0.15, 1.85);
            const sx = rightX * side;
            const sz = rightZ * side;
            // Sunlit frothy translucent V-sheet plume
            spray.burst({
              count: Math.max(2, Math.round(4 * bowIntensity)),
              position: [bx, Math.max(field.tideY + 0.06, by), bz],
              area: [0.35, 0.14, 0.45],
              velocity: [
                rover.vx * 0.42 + sx * (2.6 + speed * 0.34) - fwdX * 0.45,
                1.8 + bowIntensity * 2.4,
                rover.vz * 0.42 + sz * (2.6 + speed * 0.34) - fwdZ * 0.45,
              ],
              scatter: 0.75,
              color: [0.96, 0.99, 1.0, 0.34 * bowIntensity + 0.12],
              size: 0.24 + bowIntensity * 0.22,
              life: 0.56,
            });
            // Crisp sparkling water droplets arcing high off the front bumper
            spray.burst({
              count: Math.max(3, Math.round(7 * bowIntensity)),
              position: [bx, Math.max(field.tideY + 0.08, by), bz],
              area: [0.28, 0.10, 0.35],
              velocity: [
                rover.vx * 0.50 + sx * (3.2 + speed * 0.42) + fwdX * 0.35,
                2.3 + bowIntensity * 3.1,
                rover.vz * 0.50 + sz * (3.2 + speed * 0.42) + fwdZ * 0.35,
              ],
              scatter: 1.1,
              color: [0.98, 1.0, 1.0, 0.62],
              size: 0.055 + bowIntensity * 0.045,
              life: 0.50,
            });
          }
        }
        for (let i = 0; i < 6; i++) {
          const w = rover.wheels[i];
          if (w.waterDepth > 0.03 && (speed > 0.7 || Math.abs(w.angularVel) > 2.2)) {
            const sideSign = w.spec.localX < 0 ? -1 : 1;
            const outX = Math.cos(rover.yaw) * sideSign;
            const outZ = -Math.sin(rover.yaw) * sideSign;
            const backX = -Math.sin(rover.yaw);
            const backZ = -Math.cos(rover.yaw);
            // 1) Fine sparkling water droplets arcing outward & back from tire tread
            spray.burst({
              count: 8,
              position: [w.worldX, w.worldY - 0.22, w.worldZ],
              area: [0.22, 0.08, 0.22],
              velocity: [
                rover.vx * 0.32 + outX * (1.5 + speed * 0.26) + backX * (0.9 + speed * 0.16) + (Math.random() - 0.5) * 1.4,
                1.6 + Math.min(3.4, speed * 0.34),
                rover.vz * 0.32 + outZ * (1.5 + speed * 0.26) + backZ * (0.9 + speed * 0.16) + (Math.random() - 0.5) * 1.4,
              ],
              scatter: 1.15,
              color: [0.95, 0.98, 1.0, 0.46],
              size: 0.045 + Math.min(0.055, speed * 0.006),
              life: 0.44,
            });
            // 2) Soft airy whitewater mist puff trailing behind the wheel
            spray.burst({
              count: 3,
              position: [w.worldX + backX * 0.25, w.worldY - 0.18, w.worldZ + backZ * 0.25],
              area: [0.28, 0.12, 0.28],
              velocity: [
                rover.vx * 0.25 + outX * (0.8 + speed * 0.14),
                0.9 + Math.min(2.1, speed * 0.22),
                rover.vz * 0.25 + outZ * (0.8 + speed * 0.14),
              ],
              scatter: 0.85,
              color: [0.94, 0.97, 0.99, 0.24],
              size: 0.16 + Math.min(0.14, speed * 0.014),
              life: 0.55,
            });
          } else if (w.grounded && w.moisture > 0.38 && w.slipRatio > 0.2 && speed > 0.6) {
            spray.burst({
              count: 3,
              position: [w.worldX, w.worldY - 0.32, w.worldZ],
              area: [0.22, 0.06, 0.22],
              velocity: [
                -Math.sin(rover.yaw) * 2.8 + (Math.random() - 0.5) * 1.5,
                1.5 + w.slipRatio * 2.4,
                -Math.cos(rover.yaw) * 2.8 + (Math.random() - 0.5) * 1.5,
              ],
              scatter: 1.0,
              color: [0.11, 0.095, 0.075, 0.88],
              size: 0.13,
              life: 0.52,
            });
          } else if (w.grounded && w.grassDensity > 0.20 && speed > 1.4) {
            // Driving through bay grass: flick crisp chopped olive/straw grass blades instead of sand dust!
            const backX = -Math.sin(rover.yaw);
            const backZ = -Math.cos(rover.yaw);
            const isStraw = (i & 1) === 1;
            spray.burst({
              count: Math.min(3, 1 + Math.floor(speed * 0.22)),
              position: [w.worldX + backX * 0.28, w.worldY - 0.28, w.worldZ + backZ * 0.28],
              area: [0.22, 0.08, 0.22],
              velocity: [
                rover.vx * 0.22 + backX * (1.1 + speed * 0.24),
                0.75 + Math.min(1.1, speed * 0.12),
                rover.vz * 0.22 + backZ * (1.1 + speed * 0.24),
              ],
              scatter: 0.78,
              color: isStraw ? [0.56, 0.49, 0.26, 0.82] : [0.26, 0.34, 0.15, 0.88],
              size: 0.10 + w.grassDensity * 0.05,
              life: 0.44,
              variance: 0.3,
            });
          }

          // Sunlit dry-sand dust wake behind grounded wheels ONLY on exposed sand/dirt (NEVER on grass, water, or slipway!)
          const sandExposure = Math.max(0, 1.0 - w.grassDensity * 4.5);
          if (
            w.grounded &&
            w.waterDepth < 0.02 &&
            w.moisture <= 0.42 &&
            !w.onSlipway &&
            sandExposure > 0.05 &&
            speed > 1.2
          ) {
            const dryness = 1.0 - w.moisture / 0.42;
            const speedF = Math.min(1.0, (speed - 1.2) / 9.0);
            const slipF = Math.min(1.0, Math.abs(w.slipRatio) * 1.4);
            const dustIntensity =
              (0.35 + speedF * 0.65) *
              (0.65 + slipF * 0.55) *
              (0.45 + dryness * 0.55) *
              sandExposure;
            const backX = -Math.sin(rover.yaw);
            const backZ = -Math.cos(rover.yaw);
            const sideSign = w.spec.localX < 0 ? -1 : 1;
            const outX = Math.cos(rover.yaw) * sideSign;
            const outZ = -Math.sin(rover.yaw) * sideSign;
            sandDust.burst({
              count: Math.max(1, Math.round(1 + dustIntensity * 2.2)),
              position: [w.worldX + backX * 0.36, w.worldY - 0.34, w.worldZ + backZ * 0.36],
              area: [0.24, 0.08, 0.24],
              velocity: [
                rover.vx * 0.18 + backX * (0.9 + speed * 0.22) + outX * (0.45 + speed * 0.08),
                0.55 + dustIntensity * 0.95,
                rover.vz * 0.18 + backZ * (0.9 + speed * 0.22) + outZ * (0.45 + speed * 0.08),
              ],
              scatter: 0.72,
              color: [0.88, 0.81, 0.67, 0.11 + dustIntensity * 0.13],
              size: 0.32 + dustIntensity * 0.28,
              life: 0.85 + dustIntensity * 0.55,
              variance: 0.35,
            });
          }
        }
      }

      // Update camera target & follow angle with tactile weight, terrain rumble, impact jolts & buoyancy sway
      if (userOrbitCooldown > 0) userOrbitCooldown = Math.max(0, userOrbitCooldown - dt);
      const speedMs = rover.telemetry.speedMs;
      const speedBlend = Math.min(1, speedMs / 6.0);
      const rawAccel = dt > 0.001 ? (speedMs - prevSpeedMs) / dt : 0;
      prevSpeedMs = speedMs;
      accelSmooth += (Math.max(-6, Math.min(6, rawAccel)) - accelSmooth) * Math.min(1, dt * 5.5);

      // Exponentially damp collision impact jolts
      const joltDecay = Math.exp(-dt * 9.5);
      camJoltY *= joltDecay;
      camJoltLat *= joltDecay;
      camJoltPitch *= joltDecay;

      let rumbleY = 0;
      let rumbleX = 0;
      let swayPitch = 0;
      let swayYaw = 0;
      let weightDist = 0;

      if (!reducedMotion && cameraMode !== 'scout') {
        const modeScale = cameraMode === 'wheel' ? 1.25 : 1.0;
        const moveScale = Math.min(1, speedMs / 3.5);
        // Surface roughness: mud slip, grass tussocks, and fast wading add tactile suspension chatter
        const roughness =
          0.22 +
          rover.telemetry.slipIntensity * 0.55 +
          rover.telemetry.grassRustle * 0.45 +
          (rover.telemetry.waterDepth > 0.05 ? 0.25 : 0);
        const microAmp = 0.032 * moveScale * roughness * modeScale;
        rumbleY =
          (Math.sin(simTime * 27.3) * 0.6 + Math.sin(simTime * 43.1 + 1.4) * 0.4) * microAmp +
          camJoltY;
        rumbleX =
          (Math.cos(simTime * 21.7 + 0.8) * 0.65 + Math.sin(simTime * 36.9) * 0.35) * microAmp * 0.85 +
          camJoltLat;

        // Gentle coastal buoyancy heave & sway when floating in deep water
        if (rover.telemetry.floating) {
          rumbleY += Math.sin(simTime * 2.1) * 0.08;
          swayPitch = Math.sin(simTime * 1.6 + 0.5) * 0.012;
          swayYaw = Math.cos(simTime * 1.3) * 0.016;
        }
        // Subtle longitudinal acceleration weight (pulls slightly back under hard throttle, leans in on braking)
        weightDist = accelSmooth * 0.14;
      }

      const rightXCam = Math.cos(rover.yaw);
      const rightZCam = -Math.sin(rover.yaw);
      view.goal.target[0] = rover.x - 1.2 * (1 - speedBlend * 0.7) + rightXCam * rumbleX;
      view.goal.target[1] = rover.y + (cameraMode === 'wheel' ? 0.7 : 1.4) + rumbleY;
      view.goal.target[2] = rover.z + 2.5 * (1 - speedBlend * 0.7) + rightZCam * rumbleX;

      if (userOrbitCooldown <= 0) {
        if (cameraMode === 'chase') {
          view.goal.yaw = rover.yaw + Math.PI + (0.36 * (1 - speedBlend * 0.55)) + swayYaw;
          view.goal.pitch = 0.22 + swayPitch + camJoltPitch;
          view.goal.distance = Math.max(
            9.6,
            11.2 + Math.min(2.8, speedMs * 0.22) + weightDist,
          );
        } else if (cameraMode === 'wheel') {
          view.goal.yaw = rover.yaw + Math.PI * 0.72 + swayYaw;
          view.goal.pitch = 0.14 + swayPitch + camJoltPitch;
          view.goal.distance = 6.2 + weightDist * 0.5;
        } else {
          view.goal.pitch = 0.82;
          view.goal.distance = 52;
        }
      }
      view.update(dt);

      // Upload rover, seabirds & beacon visuals
      roverVis.update(rover);
      roverVis.flush(frame);
      seabirds.update(simTime, frame);
      props.updateBeacons(simTime, game.taggedBeacons, field.tideY);
      estuaryRender.update(simTime, field.tideY, settings.debugMode);
      flora.update(simTime, field.tideY, rover.x, rover.y, rover.z, rover.yaw);
      shrubs.update(simTime, field.tideY, rover.x, rover.y, rover.z, rover.yaw);
      const camPos = cameras.eyeOf(view.pose, eyeScratch);
      blades.update(
        camPos[0],
        camPos[2],
        simTime,
        field.tideY,
        BLADE_PIXEL_SPAN / Math.max(1, surface.height),
        rover.x,
        rover.y,
        rover.z,
        rover.yaw,
      );

      // Rebake environment sky if sun hour moved
      if (skyNeedsBake && rebakeCadence.due(dt)) {
        sky.bake(frame, daylightSource);
        skyNeedsBake = false;
      }

      // Run GPU shallow-water + mud + silt compute steps
      if (steps > 0) {
        waterMudSim.uploadWheels(rover, simClock.step);
        for (let s = 0; s < steps; s++) {
          waterMudSim.step(frame.encoder, simClock.step, field.tideY, settings.mudSoftness, simTime);
        }
      }

      // Scatter, cull and append this frame's grass blades for the indirect draws
      blades.record(frame.encoder, settings.grassBlades);

      // Update GPU sea-mist, dry-sand dust & splash/mud particles
      const pPass = frame.encoder.beginComputePass();
      seaMist.spawn(pPass);
      sandDust.spawn(pPass);
      spray.spawn(pPass);
      for (let s = 0; s < steps; s++) {
        seaMist.step(pPass);
        sandDust.step(pPass);
        spray.step(pPass);
      }
      seaMist.compact(pPass, simClock.ahead);
      sandDust.compact(pPass, simClock.ahead);
      spray.compact(pPass, simClock.ahead);
      pPass.end();

      // Render graph: shadows -> half-res prepass -> GTAO -> HDR scene -> TAA -> bloom -> finish
      early.fit();
      screen.fit();
      light.shadow.record(frame, shadowCasters);
      if (settings.occlusion) prepass.record(frame, prepassDrawn);
      occlusion.record(frame);
      scene.record(frame, sceneDrawn);
      fxPass.record(frame, fxDrawn, { clear: false });
      aa.record(frame);
      if (settings.bloom) glow.record(frame);
      final.record(frame, surface.view(frame));
    },

    destroy() {
      fxPass.destroy();
      scene.destroy();
      prepass.destroy();
      light.destroy();
      glow.destroy();
      aa.destroy();
      occlusion.destroy();
      screen.destroy();
      early.destroy();
      spray.destroy();
      sandDust.destroy();
      seaMist.destroy();
      seabirds.destroy();
      shipwreck.destroy();
      roverVis.destroy();
      blades.destroy();
      shrubs.destroy();
      flora.destroy();
      props.destroy();
      estuaryRender.destroy();
      waterMudSim.destroy();
      sky.destroy();
      pool.destroy();
    },
  };
}
