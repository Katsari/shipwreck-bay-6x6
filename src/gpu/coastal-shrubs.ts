import { srgbToLinear } from '@typegpu/color';
import { cameras, passes, shading } from '@typegpu/kit';
import { perlin2d, randf } from '@typegpu/noise';
import { d, std, type TgpuRoot } from 'typegpu';
import { baseEstuaryHeight, isOnSlipway, SLIPWAY } from '../sim/estuary-field.ts';
import { applyAerial, applyCloudShadow, cloudShadowAt, coastalMistColor, coastalMistFactor } from './atmosphere.ts';

// Coastal gorse and heather: low instanced shrubs built procedurally in the vertex shader.
//
// Each bush is a dome of small spiky sprig cards around a few woody stems.
// - Card normals are bent toward the outward direction from the crown centre (spherical normal
//   transfer), so the bush lights as one soft volume instead of many flat cards.
// - Cards deep inside the crown are darkened (inner-crown occlusion); thin sprigs glow when backlit.
// - Sprig edges use hashed alpha (a per-pixel random threshold) so TAA resolves them into soft edges
//   with exact depth and no sorting.
// - Wind has three levels driven by the same field as the grass: the whole bush sways, each sprig
//   bobs, and each card flutters. The rover pushes branches aside as it drives through.

const CARDS = 40;
const STEMS = 5;
const VERTS_PER_BUSH = (CARDS + STEMS) * 6;
const MAX_BUSHES = 900;

const GORSE_DARK = srgbToLinear(d.vec3f(0.12, 0.17, 0.07));
const GORSE_GREEN = srgbToLinear(d.vec3f(0.25, 0.32, 0.12));
const GORSE_BLOOM = srgbToLinear(d.vec3f(0.98, 0.74, 0.10));
const HEATHER_DARK = srgbToLinear(d.vec3f(0.12, 0.13, 0.07));
const HEATHER_GREEN = srgbToLinear(d.vec3f(0.26, 0.27, 0.15));
const HEATHER_BLOOM = srgbToLinear(d.vec3f(0.56, 0.34, 0.52));
const STEM_BARK = srgbToLinear(d.vec3f(0.17, 0.13, 0.09));
const SHRUB_SSS = srgbToLinear(d.vec3f(0.62, 0.70, 0.22));

const ShrubInstance = d.struct({
  posRadius: d.vec4f, // x, groundY, z, crown radius
  style: d.vec4f, // kind (0 gorse, 1 heather), height scale, seed, bloom amount
});

const ShrubParams = d.struct({
  time: d.f32,
  tideY: d.f32,
  pad0: d.f32,
  pad1: d.f32,
  rover: d.vec4f, // x, y, z, yaw
});

const ShrubVertex = d.struct({
  position: d.vec4f,
  world: d.vec3f,
  normal: d.vec3f,
  uv: d.vec2f,
  data: d.vec4f, // inner-crown AO, height ratio, card seed, stem (1) or sprig card (0)
  look: d.vec4f, // kind, bloom, cloud shadow, mist
});

const Seen = d.struct({ color: d.vec4f });

type Bush = { posRadius: d.v4f; style: d.v4f };

function onTrack(x: number, z: number): boolean {
  if (Math.abs(x - SLIPWAY.x) < SLIPWAY.width * 0.9 && z > SLIPWAY.zStart - 4 && z < SLIPWAY.zEnd + 4) return true;
  if (z >= SLIPWAY.zEnd - 2 && z <= 120) {
    const t = Math.max(0, Math.min(1, (z - SLIPWAY.zEnd) / 56));
    const cx = SLIPWAY.x - t * 18 + Math.sin(t * 3.1) * 6;
    if (Math.abs(x - cx) < 5.5) return true;
  }
  return false;
}

/** Scatters gorse in clumps on dune backs and headland slopes, and low heather on the plateaus. */
function scatterShrubs(seed: number): Bush[] {
  let s = (seed ^ 0x9e3779b9) >>> 0;
  const rand = () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
  const out: Bush[] = [];
  const slopeAt = (x: number, z: number, y: number) => {
    const gx = (baseEstuaryHeight(x + 0.8, z, seed) - y) / 0.8;
    const gz = (baseEstuaryHeight(x, z + 0.8, seed) - y) / 0.8;
    return Math.hypot(gx, gz);
  };
  const tryPlace = (x: number, z: number, kind: number, minY: number, maxSlope: number) => {
    if (out.length >= MAX_BUSHES || Math.abs(x) > 150 || Math.abs(z) > 150) return;
    if (isOnSlipway(x, z) || onTrack(x, z)) return;
    if (Math.abs(x) < 17 && z > 0 && z < 34) return; // keep the shipwreck sandbar open
    const y = baseEstuaryHeight(x, z, seed);
    if (y < minY) return;
    if (slopeAt(x, z, y) > maxSlope) return;
    const gorse = kind === 0;
    const radius = gorse ? 0.55 + rand() * 0.85 : 0.35 + rand() * 0.45;
    const hScale = gorse ? 0.62 + rand() * 0.28 : 0.38 + rand() * 0.16;
    // Gorse flowers most on sunny, higher ground
    const bloom = gorse ? Math.min(1, 0.35 + rand() * 0.55 + Math.max(0, y - 4) * 0.05) : 0.25 + rand() * 0.45;
    out.push({
      posRadius: d.vec4f(x, y - 0.04, z, radius),
      style: d.vec4f(kind, hScale, rand() * 97.0, bloom),
    });
  };

  // Gorse clumps: a centre plus 2-6 bushes huddled around it
  let attempts = 0;
  while (out.length < 560 && attempts < 4000) {
    attempts++;
    const cx = -125 + rand() * 185;
    const cz = 30 + rand() * 105;
    const n = 2 + Math.floor(rand() * 5);
    for (let i = 0; i < n; i++) {
      const a = rand() * Math.PI * 2;
      const r = rand() * 2.6;
      tryPlace(cx + Math.cos(a) * r, cz + Math.sin(a) * r, 0, 1.9, 0.6);
    }
  }
  // Heather: low scattered mounds on gentle high ground
  attempts = 0;
  while (out.length < MAX_BUSHES && attempts < 6000) {
    attempts++;
    tryPlace(-125 + rand() * 185, 34 + rand() * 100, 1, 3.2, 0.32);
  }
  return out;
}

export function createCoastalShrubs(
  root: TgpuRoot,
  noiseCache: { inject(): Parameters<TgpuRoot['pipe']>[0] },
  light: { inject(): Parameters<TgpuRoot['pipe']>[0] },
  seed = 1337,
) {
  const bushes = scatterShrubs(seed);
  const count = bushes.length;
  const bushBuf = root
    .createBuffer(d.arrayOf(ShrubInstance, Math.max(1, count)), bushes)
    .$usage('storage');
  const bushRead = bushBuf.as('readonly');
  const params = root.createUniform(ShrubParams, {
    time: 0,
    tideY: 0.05,
    pad0: 0,
    pad1: 0,
    rover: d.vec4f(0, 0, -100, 0),
  });

  const drawing: passes.Drawing<typeof ShrubVertex, d.Infer<typeof Seen>> = {
    label: 'coastal-gorse-heather',
    Vertex: ShrubVertex,
    primitive: { cullMode: 'none' },
    at: (vertexIndex: number, instanceIndex: number) => {
      'use gpu';
      const b = bushRead.$[instanceIndex];
      const p = params.$;
      const base = b.posRadius.xyz;
      const r = b.posRadius.w;
      const kind = b.style.x;
      const hs = b.style.y;
      const bseed = b.style.z;

      const card = std.intdiv(vertexIndex, d.u32(6));
      const corner = vertexIndex - card * d.u32(6);
      // Quad corners for two triangles: (0,0) (1,0) (0,1) | (1,0) (1,1) (0,1)
      const cu = std.select(d.f32(0.0), d.f32(1.0), corner === d.u32(1) || corner === d.u32(3) || corner === d.u32(4));
      const cv = std.select(d.f32(0.0), d.f32(1.0), corner === d.u32(2) || corner === d.u32(4) || corner === d.u32(5));
      const isStem = card >= d.u32(CARDS);

      randf.seed2(d.vec2f(bseed * 0.731 + d.f32(card) * 0.173, d.f32(card) * 0.619 + bseed * 0.057));
      const u1 = randf.sample();
      const u2 = randf.sample();
      const u3 = randf.sample();
      const u4 = randf.sample();
      const u5 = randf.sample();
      const crownH = r * hs;
      const crownC = d.vec3f(0.0, crownH * 0.55, 0.0);

      let local = d.vec3f(0.0);
      let nrm = d.vec3f(0.0, 1.0, 0.0);
      let ao = d.f32(1.0);
      if (isStem) {
        // Woody stems fanning up from the root into the crown
        const a = u1 * 6.2831853;
        const outDir = d.vec3f(std.cos(a), 0.0, std.sin(a));
        const side = d.vec3f(-outDir.z, 0.0, outDir.x);
        const top = std.add(std.mul(r * (0.25 + u2 * 0.3), outDir), d.vec3f(0.0, crownH * (0.7 + u3 * 0.3), 0.0));
        const w = r * 0.035 * (1.0 - cv * 0.6);
        local = std.add(std.mul(cv, top), std.mul((cu - 0.5) * w, side));
        nrm = std.normalize(std.add(outDir, d.vec3f(0.0, 0.4, 0.0)));
        ao = 0.35 + cv * 0.35;
      } else {
        // Sprig card on an ellipsoidal dome, biased to the outer shell so the silhouette stays full
        const phi = u1 * 6.2831853;
        const cosT = std.pow(u2, 0.65);
        const sinT = std.sqrt(std.max(1.0 - cosT * cosT, d.f32(0.0)));
        const radial = 0.5 + 0.5 * std.sqrt(u3);
        const outward = d.vec3f(sinT * std.cos(phi), cosT, sinT * std.sin(phi));
        const center = std.add(crownC, d.vec3f(outward.x * r * radial, outward.y * crownH * 0.55 * radial, outward.z * r * radial));
        // Random card facing, leaning outward
        const rnd = std.normalize(d.vec3f(u4 - 0.5, u5 - 0.3, u1 - u3));
        const cardN = std.normalize(std.mix(rnd, outward, d.f32(0.5)));
        const t1 = std.normalize(std.cross(d.vec3f(0.0, 1.0, 0.0001), cardN));
        const t2 = std.cross(cardN, t1);
        const size = r * std.mix(d.f32(0.62), d.f32(0.5), kind) * (0.75 + u4 * 0.5);
        local = std.add(center, std.add(std.mul((cu - 0.5) * size, t1), std.mul((cv - 0.5) * size, t2)));
        local.y = std.max(local.y, d.f32(0.03));
        // Spherical normal transfer: light the bush as one volume
        nrm = std.normalize(std.mix(cardN, outward, d.f32(0.8)));
        // Inner-crown occlusion from how deep the card sits
        ao = std.smoothstep(0.35, 1.0, radial) * 0.55 + 0.45 * std.saturate(center.y / std.max(crownH, 0.01));
      }

      const heightRatio = std.saturate(local.y / std.max(crownH * 1.1, 0.01));

      // Level 1: whole-bush sway on the shared grass wind field
      const windPhase = p.time * 1.75 + base.x * 0.085 + base.z * 0.065;
      const gust = std.sin(windPhase) * 0.65 + std.sin(windPhase * 2.2 + 1.1) * 0.35;
      const sway = std.pow(heightRatio, 1.8) * r * 0.10 * (0.6 + gust * 0.5);
      // Level 2: each sprig bobs on its own phase
      const bob = std.sin(p.time * 3.1 + u1 * 17.0 + base.x) * 0.025 * r * heightRatio;
      // Level 3: card corners flutter along the card normal
      const flutter = std.sin(p.time * 9.3 + u2 * 31.0 + cu * 2.0) * 0.012 * r * std.select(d.f32(1.0), d.f32(0.0), isStem);
      local = std.add(local, d.vec3f(sway + bob * 0.5, bob, sway * 0.38));
      local = std.add(local, std.mul(flutter, nrm));

      // Rover push-aside: branches bend radially away from the hull as it drives through
      let world = std.add(base, local);
      const rd = d.vec2f(world.x - p.rover.x, world.z - p.rover.z);
      const cosY = std.cos(p.rover.w);
      const sinY = std.sin(p.rover.w);
      const lx = rd.x * cosY - rd.y * sinY;
      const lz = rd.x * sinY + rd.y * cosY;
      const boxDist = std.max(std.abs(lx) - 1.35, std.abs(lz) - 2.5);
      const push = (1.0 - std.smoothstep(-0.4, 0.9, boxDist)) * heightRatio;
      const pushDir = std.normalize(std.add(rd, d.vec2f(0.0001, 0.0001)));
      world = std.add(world, d.vec3f(pushDir.x * push * r * 0.9, -push * crownH * 0.45, pushDir.y * push * r * 0.9));

      const s = shading.settings();
      const sunDir = std.normalize(s.sunDirection);
      const isDay = std.smoothstep(0.28, 0.55, s.sunIntensity);
      const dist = std.length(std.sub(cameras.current.$.position, world));
      const cloudShad = cloudShadowAt(base.xz, p.time);
      const mist = coastalMistFactor(world, p.tideY, dist, p.time, sunDir.y, isDay);

      return ShrubVertex({
        position: cameras.toClip(world),
        world,
        normal: nrm,
        uv: d.vec2f(cu, cv),
        data: d.vec4f(ao, heightRatio, u3 * 7.0 + u5, std.select(d.f32(0.0), d.f32(1.0), isStem)),
        look: d.vec4f(kind, b.style.w, cloudShad, mist),
      });
    },
    cutout: (v) => {
      'use gpu';
      if (v.data.w > 0.5) {
        return false;
      }
      // Spiky sprig silhouette: radial spines broken up by noise
      const q = std.sub(std.mul(2.0, v.uv), d.vec2f(1.0));
      const len = std.length(q);
      const ang = std.atan2(q.y, q.x);
      const spikes = 0.5 + 0.5 * std.cos(ang * 9.0 + v.data.z * 6.0);
      const breakup = perlin2d.sample(std.add(std.mul(4.5, v.uv), d.vec2f(v.data.z * 3.1, v.data.z))) * 0.5 + 0.5;
      const alpha = std.smoothstep(1.0, 0.62, len / (0.55 + 0.45 * spikes * spikes)) * (0.55 + breakup * 0.65);
      // Hashed alpha: interleaved gradient noise threshold, resolved into soft edges by TAA
      const ign = std.fract(52.9829189 * std.fract(0.06711056 * v.position.x + 0.00583715 * v.position.y));
      return alpha < ign * 0.85 + 0.08;
    },
    pixelOf: (v) => {
      'use gpu';
      const kind = v.look.x;
      const bloomAmt = v.look.y;
      const cloudShad = v.look.z;
      const mistAmt = v.look.w;
      const ao = v.data.x;
      const hRatio = v.data.y;
      const isStem = v.data.w;

      const toEye = std.sub(cameras.current.$.position, v.world);
      const dist = std.length(toEye);
      const viewDir = std.div(toEye, std.max(dist, 0.001));

      const tone = std.fract(v.data.z * 0.37);
      const gorse = std.mix(GORSE_DARK, GORSE_GREEN, std.saturate(hRatio * 0.7 + tone * 0.5));
      const heather = std.mix(HEATHER_DARK, HEATHER_GREEN, std.saturate(hRatio * 0.6 + tone * 0.5));
      let col = std.mix(gorse, heather, kind);
      // Blossom clusters on the sunny outer crown: golden gorse pea-flowers, mauve heather bells
      const bloomNoise = perlin2d.sample(std.add(std.mul(5.5, v.uv), d.vec2f(v.data.z * 7.3, v.data.z * 2.9))) * 0.5 + 0.5;
      const bloomMask = std.smoothstep(0.54, 0.66, bloomNoise) * bloomAmt * std.smoothstep(0.35, 0.8, ao) * (1.0 - isStem);
      col = std.mix(col, std.mix(GORSE_BLOOM, HEATHER_BLOOM, kind), bloomMask);
      col = std.mix(col, STEM_BARK, isStem);

      const nrm = std.normalize(v.normal);
      const s = shading.settings();
      const sunDir = std.normalize(s.sunDirection);
      const sunInt = s.sunIntensity;
      const isDay = std.smoothstep(0.28, 0.55, sunInt);
      const pt = shading.Point({ position: v.world, normal: nrm, view: viewDir, uv: v.uv, uv1: d.vec2f(0) });
      const sunVis = shading.sunShare(pt) * (1.0 - cloudShad * 0.72) * std.saturate(sunDir.y * 3.5);
      const ndotl = std.saturate((std.dot(nrm, sunDir) + 0.3) / 1.3);
      const skyFill = std.mix(d.vec3f(0.10, 0.14, 0.22), d.vec3f(0.40, 0.50, 0.62), isDay);
      let lit = std.mul(col, std.add(std.mul(ao * (0.45 + 0.55 * nrm.y), skyFill), std.mul(ndotl * sunInt * sunVis * ao, s.sunColor)));
      // Backlit translucency through thin outer sprigs
      const back = std.pow(std.saturate(std.dot(std.mul(-1.0, viewDir), sunDir)), 4.0);
      const sss = back * std.smoothstep(0.5, 1.0, ao) * sunVis * sunInt * 0.35 * (1.0 - isStem);
      lit = std.add(lit, std.mul(sss, std.mul(std.mix(SHRUB_SSS, GORSE_BLOOM, bloomMask), s.sunColor)));

      lit = applyCloudShadow(lit, cloudShad, sunDir.y, isDay);
      lit = std.mix(lit, coastalMistColor(sunDir, s.sunColor, sunInt, viewDir), mistAmt);
      lit = applyAerial(lit, v.world);
      return Seen({ color: d.vec4f(lit, 1) });
    },
    color: passes.shaded,
    // Lighting too, because the depth prepass and shadow passes that draw shrubs do not provide it
    inject: () => (cfg) => cfg.pipe(noiseCache.inject()).pipe(light.inject()),
    draw(pass) {
      if (count > 0) {
        pass.draw(VERTS_PER_BUSH, count);
      }
    },
  };

  const rover = d.vec4f();
  return {
    drawing,
    count,
    update(time: number, tideY: number, roverX: number, roverY: number, roverZ: number, roverYaw: number) {
      rover.x = roverX;
      rover.y = roverY;
      rover.z = roverZ;
      rover.w = roverYaw;
      params.patch({ time, tideY, rover });
    },
    destroy() {
      bushBuf.destroy();
    },
  };
}
