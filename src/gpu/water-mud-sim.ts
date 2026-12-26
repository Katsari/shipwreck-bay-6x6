import { d, std, tgpu, type TgpuRoot } from 'typegpu';
import {
  baseEstuaryHeight,
  CELL_SIZE,
  HALF_WORLD,
  isOnSlipway,
  SIM_RES,
  WORLD_SIZE,
} from '../sim/estuary-field.ts';
import type { AmphibiousRover } from '../sim/vehicle.ts';

export const SIM_CELLS = SIM_RES * SIM_RES;
export const SIM_WG = 8;
const CELLS = SIM_CELLS;
const WG = SIM_WG;
const GROUPS = Math.ceil(SIM_RES / WG);

export const BRIDGE_RES_X = 64;
export const BRIDGE_RES_Z = 192;
const BRIDGE_CELLS = BRIDGE_RES_X * BRIDGE_RES_Z;
const BRIDGE_GROUPS_X = Math.ceil(BRIDGE_RES_X / WG);
const BRIDGE_GROUPS_Z = Math.ceil(BRIDGE_RES_Z / WG);

export const SimParams = d.struct({
  dt: d.f32,
  tideY: d.f32,
  mudSoftness: d.f32,
  time: d.f32,
  slipwayX: d.f32,
  slipwayHalfW: d.f32,
  slipwayZ0: d.f32,
  slipwayZ1: d.f32,
});

export const WheelImpulse = d.struct({
  posAndRad: d.vec4f, // x, z, radius, sinkRate
  motion: d.vec4f, // slip, waterWave, fwdX, fwdZ
  carry: d.vec4f, // wetness, mudCoat, groundedSpeed, 0
});

export type SimDebugMode = 'final' | 'water' | 'velocity' | 'mud' | 'silt';

export function createWaterMudSim(root: TgpuRoot, seed = 1337) {
  // Upload exact analytical bathymetry from CPU so GPU & CPU agree to the millimetre
  const initialBase = new Float32Array(CELLS);
  const initialState = new Float32Array(CELLS * 4);
  const initialFlux = new Float32Array(CELLS * 4);
  const initialVel = new Float32Array(CELLS * 2);
  const initialBridgeMarks = new Float32Array(BRIDGE_CELLS * 2);

  for (let iz = 0; iz < SIM_RES; iz++) {
    const z = ((iz + 0.5) / SIM_RES) * WORLD_SIZE - HALF_WORLD;
    for (let ix = 0; ix < SIM_RES; ix++) {
      const x = ((ix + 0.5) / SIM_RES) * WORLD_SIZE - HALF_WORLD;
      const idx = iz * SIM_RES + ix;
      const h = baseEstuaryHeight(x, z, seed);
      initialBase[idx] = h;
      const waterDepth = Math.max(0, 0.05 - h);
      const moisture = isOnSlipway(x, z)
        ? 0.05
        : Math.max(0, Math.min(1, 1 - (h - 0.05) / 0.38));
      initialState[idx * 4 + 0] = h;
      initialState[idx * 4 + 1] = waterDepth;
      initialState[idx * 4 + 2] = moisture;
      initialState[idx * 4 + 3] = 0;
    }
  }

  const baseBedBuf = root.createBuffer(d.arrayOf(d.f32, CELLS)).$usage('storage');
  const stateABuf = root.createBuffer(d.arrayOf(d.vec4f, CELLS)).$usage('storage');
  const stateBBuf = root.createBuffer(d.arrayOf(d.vec4f, CELLS)).$usage('storage');
  const fluxABuf = root.createBuffer(d.arrayOf(d.vec4f, CELLS)).$usage('storage');
  const fluxBBuf = root.createBuffer(d.arrayOf(d.vec4f, CELLS)).$usage('storage');
  const velBuf = root.createBuffer(d.arrayOf(d.vec2f, CELLS)).$usage('storage');
  const bridgeMarksBuf = root.createBuffer(d.arrayOf(d.vec2f, BRIDGE_CELLS)).$usage('storage');

  const paramsUniform = root.createUniform(SimParams, {
    dt: 1 / 60,
    tideY: 0.05,
    mudSoftness: 1.0,
    time: 0,
    slipwayX: -25,
    slipwayHalfW: 3.4,
    slipwayZ0: 22,
    slipwayZ1: 46,
  });

  const wheelsBuf = root.createBuffer(d.arrayOf(WheelImpulse, 6)).$usage('storage');

  const writeInitialData = () => {
    baseBedBuf.write(initialBase.buffer);
    stateABuf.write(initialState.buffer);
    stateBBuf.write(initialState.buffer);
    fluxABuf.write(initialFlux.buffer);
    fluxBBuf.write(initialFlux.buffer);
    velBuf.write(initialVel.buffer);
    bridgeMarksBuf.write(initialBridgeMarks.buffer);
  };
  writeInitialData();

  const baseRead = baseBedBuf.as('readonly');
  const stateARead = stateABuf.as('readonly');
  const stateAMut = stateABuf.as('mutable');
  const stateBRead = stateBBuf.as('readonly');
  const stateBMut = stateBBuf.as('mutable');
  const fluxARead = fluxABuf.as('readonly');
  const fluxAMut = fluxABuf.as('mutable');
  const fluxBRead = fluxBBuf.as('readonly');
  const fluxBMut = fluxBBuf.as('mutable');
  const velMut = velBuf.as('mutable');
  const velRead = velBuf.as('readonly');
  const bridgeMarksMut = bridgeMarksBuf.as('mutable');
  const bridgeMarksRead = bridgeMarksBuf.as('readonly');
  const wheelsRead = wheelsBuf.as('readonly');

  // Pass 1: Wheel-mud displacement, chevron tread imprint, water bow-wave push, and silt injection.
  // Operates in-place on stateA.
  const wheelInteract = tgpu.computeFn({
    workgroupSize: [WG, WG],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= SIM_RES || gid.y >= SIM_RES) {
      return;
    }
    const idx = gid.y * SIM_RES + gid.x;
    const p = paramsUniform.$;
    const wx = ((d.f32(gid.x) + 0.5) / d.f32(SIM_RES)) * d.f32(WORLD_SIZE) - d.f32(HALF_WORLD);
    const wz = ((d.f32(gid.y) + 0.5) / d.f32(SIM_RES)) * d.f32(WORLD_SIZE) - d.f32(HALF_WORLD);

    const onSlip =
      std.abs(wx - p.slipwayX) <= p.slipwayHalfW &&
      wz >= p.slipwayZ0 &&
      wz <= p.slipwayZ1;

    let st = d.vec4f(stateAMut.$[idx]);
    const baseY = baseRead.$[idx];

    for (let i = 0; i < 6; i++) {
      const w = wheelsRead.$[i];
      const dx = wx - w.posAndRad.x;
      const dz = wz - w.posAndRad.y;
      const rad = w.posAndRad.z;
      const distSq = dx * dx + dz * dz;
      const outerRad = rad * 2.2;
      if (distSq < outerRad * outerRad) {
        const dist = std.sqrt(distSq);
        const sinkRate = w.posAndRad.w;
        if (!onSlip && sinkRate > 0.0001) {
          if (dist < rad) {
            const normR = dist / rad;
            const falloff = std.pow(1.0 - normR * normR, 0.90);
            const newMud = std.max(baseY - 0.30, st.x - sinkRate * falloff);
            st.x = newMud;
            // Force pore water to the surface only in damp tidal sand/mud, not dry upland grass.
            if (st.z > 0.28) {
              st.z = std.min(1.0, st.z + falloff * 0.12);
            }
          } else {
            const t = (dist - rad) / (rad * 1.2);
            const berm = std.sin(t * 3.14159) * sinkRate * 0.20;
            st.x = std.min(baseY + 0.12, st.x + berm);
          }
        }

        // Stamp persistent grass flattening (st.w on dry land) + transfer live tire wetness (w.carry.x -> st.z)
        if (!onSlip && dist < rad * 1.35) {
          const wNorm = dist / (rad * 1.35);
          const flatFalloff = 1.0 - wNorm * wNorm;
          if (st.y < 0.015) {
            st.w = std.max(st.w, flatFalloff);
          }
          if (w.carry.x > 0.04) {
            st.z = std.max(st.z, w.carry.x * flatFalloff * 0.96);
          }
        }

        // Shallow-water bow wave displacement & suspended silt plume
        const waveForce = w.motion.y;
        if (st.y > 0.015 && waveForce > 0.001) {
          const along = dx * w.motion.z + dz * w.motion.w;
          const waveProfile = std.exp(-distSq / (rad * rad * 1.8));
          // Pile water slightly ahead of the wheel, trough slightly behind
          const bowPush = (along / (rad + 0.4)) * waveProfile * waveForce * 0.09;
          st.y = std.max(0.0, st.y + bowPush);

          // Churn submerged mud into a rich billowing tan-ochre suspended silt plume
          const siltAdd = waveProfile * (0.42 + w.motion.x * 0.95) * p.dt * 2.9;
          st.w = std.min(1.0, st.w + siltAdd);
        }
      }
    }

    stateAMut.$[idx] = d.vec4f(st);
  });

  // Pass 2: Saint-Venant shallow-water pipe outflow flux (reads stateA + fluxA -> writes fluxB)
  const fluxStep = tgpu.computeFn({
    workgroupSize: [WG, WG],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= SIM_RES || gid.y >= SIM_RES) {
      return;
    }
    const ix = d.i32(gid.x);
    const iz = d.i32(gid.y);
    const idx = gid.y * SIM_RES + gid.x;
    const p = paramsUniform.$;

    const st = stateARead.$[idx];
    const h = st.y;
    const surf = st.x + h;

    const iL = gid.y * SIM_RES + d.u32(std.max(0, ix - 1));
    const iR = gid.y * SIM_RES + d.u32(std.min(SIM_RES - 1, ix + 1));
    const iT = d.u32(std.max(0, iz - 1)) * SIM_RES + gid.x;
    const iB = d.u32(std.min(SIM_RES - 1, iz + 1)) * SIM_RES + gid.x;

    const sL = stateARead.$[iL].x + stateARead.$[iL].y;
    const sR = stateARead.$[iR].x + stateARead.$[iR].y;
    const sT = stateARead.$[iT].x + stateARead.$[iT].y;
    const sB = stateARead.$[iB].x + stateARead.$[iB].y;

    const oldF = fluxARead.$[idx];
    const damping = d.f32(0.965);
    const accel = (9.81 * p.dt) / d.f32(CELL_SIZE);

    let fL = std.max(d.f32(0), oldF.x * damping + (surf - sL) * accel);
    let fR = std.max(d.f32(0), oldF.y * damping + (surf - sR) * accel);
    let fT = std.max(d.f32(0), oldF.z * damping + (surf - sT) * accel);
    let fB = std.max(d.f32(0), oldF.w * damping + (surf - sB) * accel);

    if (ix === 0) {
      fL = 0;
    }
    if (ix === SIM_RES - 1) {
      fR = 0;
    }
    if (iz === 0) {
      fT = 0;
    }
    if (iz === SIM_RES - 1) {
      fB = 0;
    }

    // Mass-conservation scaling factor K so cell never drains below 0 water
    const outSum = fL + fR + fT + fB;
    const maxOut = (h * d.f32(CELL_SIZE)) / std.max(p.dt, 0.001);
    const k = outSum > 0.00001 ? std.min(d.f32(1), maxOut / outSum) : d.f32(1);

    fluxBMut.$[idx] = d.vec4f(fL * k, fR * k, fT * k, fB * k);
  });

  // Pass 3: Integrate water depth, velocity, moisture seepage, mud slump, and silt advection
  // Reads stateA + fluxB -> writes stateB + fluxA (copy) + vel
  const integrateStep = tgpu.computeFn({
    workgroupSize: [WG, WG],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= SIM_RES || gid.y >= SIM_RES) {
      return;
    }
    const ix = d.i32(gid.x);
    const iz = d.i32(gid.y);
    const idx = gid.y * SIM_RES + gid.x;
    const p = paramsUniform.$;

    const st = stateARead.$[idx];
    const fC = fluxBRead.$[idx];

    const iL = gid.y * SIM_RES + d.u32(std.max(0, ix - 1));
    const iR = gid.y * SIM_RES + d.u32(std.min(SIM_RES - 1, ix + 1));
    const iT = d.u32(std.max(0, iz - 1)) * SIM_RES + gid.x;
    const iB = d.u32(std.min(SIM_RES - 1, iz + 1)) * SIM_RES + gid.x;

    const fFromL = ix > 0 ? fluxBRead.$[iL].y : d.f32(0);
    const fFromR = ix < SIM_RES - 1 ? fluxBRead.$[iR].x : d.f32(0);
    const fFromT = iz > 0 ? fluxBRead.$[iT].w : d.f32(0);
    const fFromB = iz < SIM_RES - 1 ? fluxBRead.$[iB].z : d.f32(0);

    const inflow = fFromL + fFromR + fFromT + fFromB;
    const outflow = fC.x + fC.y + fC.z + fC.w;
    let newWater = std.max(d.f32(0), st.y + ((inflow - outflow) * p.dt) / d.f32(CELL_SIZE));

    // Keep lagoon water level synchronized with rising CPU tideY everywhere (while preserving live bow waves & wakes!)
    const tideTarget = std.max(d.f32(0), p.tideY - st.x);
    if (iz <= 4 || iz >= SIM_RES - 5 || ix <= 4 || ix >= SIM_RES - 5) {
      const wave = std.sin(p.time * 1.4 + d.f32(ix) * 0.08 + d.f32(iz) * 0.05) * 0.03;
      newWater = std.mix(newWater, std.max(d.f32(0), p.tideY + wave - st.x), 0.35);
    } else if (tideTarget > 0.002) {
      newWater = std.mix(newWater, tideTarget, std.min(d.f32(0.08), p.dt * 0.85));
    } else if (st.x > p.tideY + 0.65 && newWater < 0.03) {
      // Prevent phantom water film from ever lingering on dry upland hills
      newWater = d.f32(0);
    }

    // 2D horizontal water velocity (m/s)
    const avgDepth = std.max(d.f32(0.04), (st.y + newWater) * 0.5);
    const vx = std.clamp((fFromL - fC.x + fC.y - fFromR) / (2 * avgDepth), -4.0, 4.0);
    const vz = std.clamp((fFromT - fC.z + fC.w - fFromB) / (2 * avgDepth), -4.0, 4.0);
    velMut.$[idx] = d.vec2f(vx, vz);

    // Semi-Lagrangian silt advection in water; on dry land st.w holds persistent flattened grass tracks (slow spring-back!)
    const srcX = std.clamp(d.f32(ix) - (vx * p.dt) / d.f32(CELL_SIZE), 0, d.f32(SIM_RES - 1));
    const srcZ = std.clamp(d.f32(iz) - (vz * p.dt) / d.f32(CELL_SIZE), 0, d.f32(SIM_RES - 1));
    const sIdx = d.u32(std.round(srcZ)) * SIM_RES + d.u32(std.round(srcX));
    const advSilt = stateARead.$[sIdx].w;
    let newSilt = d.f32(0);
    if (newWater > 0.02) {
      newSilt = std.max(d.f32(0), advSilt * (1 - d.f32(0.11) * p.dt));
    } else {
      // Dry-land grass flattening persists and slowly springs back over ~45 seconds
      newSilt = std.max(d.f32(0), st.w * (1 - d.f32(0.02) * p.dt));
    }

    // Moisture diffusion & capillary wicking from water/pushed waves into surrounding sand & grass
    const nMoist =
      (stateARead.$[iL].z + stateARead.$[iR].z + stateARead.$[iT].z + stateARead.$[iB].z) * 0.25;
    let newMoist = st.z;
    if (newWater > 0.005) {
      newMoist = std.min(d.f32(1), st.z + p.dt * 3.5);
    } else {
      // Gentle drying on upland grass/sand while preserving wet tire tracks clearly
      newMoist = std.clamp(std.mix(st.z, nMoist, p.dt * 0.18) - p.dt * 0.008, 0.0, 1.0);
    }

    // Natural angle-of-repose slumping: dry loose sand relaxes smoothly into soft edges,
    // Cohesive damp sand and mud hold firmer carved rut walls.
    const avgMud =
      (stateARead.$[iL].x + stateARead.$[iR].x + stateARead.$[iT].x + stateARead.$[iB].x) * 0.25;
    const diff = avgMud - st.x;
    const slumpRate = std.mix(d.f32(0.28), d.f32(0.11), std.smoothstep(0.10, 0.55, newMoist));
    const slump = std.abs(diff) > 0.14 ? diff * p.dt * slumpRate : d.f32(0);
    const newMud = st.x + slump;

    stateBMut.$[idx] = d.vec4f(newMud, newWater, newMoist, newSilt);
    fluxAMut.$[idx] = d.vec4f(fC);
  });

  // Pass 4: Copy stateB -> stateA so readers always bind stateA cleanly
  const copyBack = tgpu.computeFn({
    workgroupSize: [WG, WG],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= SIM_RES || gid.y >= SIM_RES) {
      return;
    }
    const idx = gid.y * SIM_RES + gid.x;
    stateAMut.$[idx] = d.vec4f(stateBRead.$[idx]);
  });

  // Pass 5: High-resolution (~10 cm) wooden bridge tire-mark map (wetness when wheels are wet, dirt/sand otherwise)
  const bridgeMarkStep = tgpu.computeFn({
    workgroupSize: [WG, WG],
    in: { gid: d.builtin.globalInvocationId },
  })(({ gid }) => {
    'use gpu';
    if (gid.x >= BRIDGE_RES_X || gid.y >= BRIDGE_RES_Z) {
      return;
    }
    const idx = gid.y * BRIDGE_RES_X + gid.x;
    const p = paramsUniform.$;
    const u = (d.f32(gid.x) + 0.5) / d.f32(BRIDGE_RES_X);
    const v = (d.f32(gid.y) + 0.5) / d.f32(BRIDGE_RES_Z);
    const wx = p.slipwayX - p.slipwayHalfW + u * (p.slipwayHalfW * 2.0);
    const wz = p.slipwayZ0 + v * (p.slipwayZ1 - p.slipwayZ0);

    let mark = d.vec2f(bridgeMarksMut.$[idx]);
    // Wet timber slowly evaporates in coastal sun (~2 min full dry); dry dirt stays until washed/reset
    mark.x = std.max(d.f32(0), mark.x - p.dt * 0.0085);

    for (let i = 0; i < 6; i++) {
      const w = wheelsRead.$[i];
      const groundedSpeed = w.carry.z;
      if (groundedSpeed > 0.05) {
        const dx = wx - w.posAndRad.x;
        const dz = wz - w.posAndRad.y;
        const tireRad = w.posAndRad.z * 0.62;
        const distSq = dx * dx + dz * dz;
        if (distSq < tireRad * tireRad) {
          const dist = std.sqrt(distSq);
          const falloff = std.smoothstep(1.0, 0.24, dist / tireRad);
          const wet = w.carry.x;
          const dirt = w.carry.y;
          // Only leave wet wood marks when the tire itself is actually wet
          if (wet > 0.04) {
            mark.x = std.max(mark.x, falloff * wet);
          }
          // Otherwise (or alongside wetness), transfer matte sand/earth/mud from the tire tread
          if (dirt > 0.04) {
            mark.y = std.max(mark.y, falloff * dirt * 0.88);
          }
        }
      }
    }

    bridgeMarksMut.$[idx] = d.vec2f(mark);
  });

  const wheelPipeline = root.createComputePipeline({ compute: wheelInteract });
  const fluxPipeline = root.createComputePipeline({ compute: fluxStep });
  const integratePipeline = root.createComputePipeline({ compute: integrateStep });
  const copyPipeline = root.createComputePipeline({ compute: copyBack });
  const bridgeMarkPipeline = root.createComputePipeline({ compute: bridgeMarkStep });

  const wheelScratch = new Float32Array(6 * 12);

  return {
    stateRead: stateARead,
    baseRead,
    velRead,
    bridgeMarksRead,
    reset: writeInitialData,

    uploadWheels(rover: AmphibiousRover, dt: number) {
      const fwdX = Math.sin(rover.yaw);
      const fwdZ = Math.cos(rover.yaw);
      const speed = rover.telemetry.speedMs;
      for (let i = 0; i < 6; i++) {
        const w = rover.wheels[i];
        const o = i * 12;
        wheelScratch[o + 0] = w.worldX;
        wheelScratch[o + 1] = w.worldZ;
        wheelScratch[o + 2] = Math.max(0.54, rover.tireMode.width * 1.24);
        const dryBaseSink = 0.062 + Math.min(1, w.moisture * 1.4) * 0.045;
        const effSink = w.grounded ? Math.max(dryBaseSink, Math.min(0.20, w.sinkage * 1.05)) : 0;
        wheelScratch[o + 3] = w.grounded
          ? effSink * (0.28 + speed * 0.14 + w.slipRatio * 0.48) * dt * 2.5
          : 0;
        wheelScratch[o + 4] = w.slipRatio;
        wheelScratch[o + 5] = w.waterDepth > 0.02 ? Math.min(1.5, speed * 0.2 + Math.abs(w.angularVel) * 0.05) : 0;
        wheelScratch[o + 6] = fwdX;
        wheelScratch[o + 7] = fwdZ;
        wheelScratch[o + 8] = w.wetness;
        wheelScratch[o + 9] = w.mudCoat;
        wheelScratch[o + 10] = w.grounded ? 0.25 + speed : 0;
        wheelScratch[o + 11] = 0;
      }
      wheelsBuf.write(wheelScratch.buffer);
    },

    step(encoder: ReturnType<TgpuRoot['createCommandEncoder']>, dt: number, tideY: number, mudSoftness: number, time: number) {
      paramsUniform.patch({ dt, tideY, mudSoftness, time });
      const pass = encoder.beginComputePass();
      pass.setPipeline(wheelPipeline);
      pass.dispatchWorkgroups(GROUPS, GROUPS);
      pass.setPipeline(bridgeMarkPipeline);
      pass.dispatchWorkgroups(BRIDGE_GROUPS_X, BRIDGE_GROUPS_Z);
      pass.setPipeline(fluxPipeline);
      pass.dispatchWorkgroups(GROUPS, GROUPS);
      pass.setPipeline(integratePipeline);
      pass.dispatchWorkgroups(GROUPS, GROUPS);
      pass.setPipeline(copyPipeline);
      pass.dispatchWorkgroups(GROUPS, GROUPS);
      pass.end();
    },

    initAsync: async () => {
      await Promise.all([
        wheelPipeline.initAsync(),
        bridgeMarkPipeline.initAsync(),
        fluxPipeline.initAsync(),
        integratePipeline.initAsync(),
        copyPipeline.initAsync(),
      ]);
    },

    destroy() {
      baseBedBuf.destroy();
      stateABuf.destroy();
      stateBBuf.destroy();
      fluxABuf.destroy();
      fluxBBuf.destroy();
      velBuf.destroy();
      bridgeMarksBuf.destroy();
      wheelsBuf.destroy();
    },
  };
}

export type WaterMudSim = ReturnType<typeof createWaterMudSim>;
