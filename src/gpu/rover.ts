import { srgbToLinear } from '@typegpu/color';
import { gltf, instances, type meshPool } from '@typegpu/kit';
import { meshes } from '@typegpu/kit/geometry';
import { d, type TgpuRoot } from 'typegpu';
import { quat } from 'wgpu-matrix';
import { WHEEL_SPECS, type AmphibiousRover } from '../sim/vehicle.ts';

const WHEEL_NAMES = [
  'wheel_fl',
  'wheel_fr',
  'wheel_ml',
  'wheel_mr',
  'wheel_rl',
  'wheel_rr',
] as const;

const STROBE_AMBER = srgbToLinear(d.vec3f(1.0, 0.55, 0.06));

export async function createRoverVisual(root: TgpuRoot, pool: meshPool.MeshPool) {
  const response = await fetch('/models/rover-6x6.glb');
  if (!response.ok) {
    throw new Error(`Failed to load /models/rover-6x6.glb (${response.status})`);
  }
  const bytes = await response.arrayBuffer();
  const parsed = gltf.read(bytes, { parts: WHEEL_NAMES });

  // Strip unintended baked GLB emissive factors (e.g. tire rubber phongE2 / trim phongE4)
  // so tires and hull stay properly dark under moonlit night lighting.
  const clearEmission = (bundle: { meshes: ReadonlyArray<{ material?: { emission?: readonly [number, number, number] } }> }) => {
    for (const m of bundle.meshes) {
      if (m.material) {
        (m.material as { emission?: readonly [number, number, number] }).emission = [0, 0, 0];
      }
    }
  };
  clearEmission(parsed);
  for (const name of WHEEL_NAMES) {
    clearEmission(parsed.parts[name]);
  }

  const chassisMesh = pool.add(parsed);
  const wheelMeshes = WHEEL_NAMES.map((name) => pool.add(parsed.parts[name]));

  // Small procedural amber strobe beacon mounted on the roof rack
  const strobeGeo = meshes.cylinder({ radius: 0.11, height: 0.18, radialSegments: 12 });
  const strobeMesh = pool.add(strobeGeo);

  await Promise.all([chassisMesh.ready, ...wheelMeshes.map((w) => w.ready)]);

  // history: true enables accurate TAA motion vectors on moving chassis and spinning wheels
  const roverInstances = instances.create(root, pool, { capacity: 64, history: true });
  const chassisId = roverInstances.add(chassisMesh, { position: [0, 0, 0] });
  const wheelIds = wheelMeshes.map((wm, i) =>
    roverInstances.add(wm, {
      position: [WHEEL_SPECS[i].localX, WHEEL_SPECS[i].localY, WHEEL_SPECS[i].localZ],
    }),
  );
  const strobeId = roverInstances.add(strobeMesh, {
    position: [0, 2.35, 0.45],
    color: [STROBE_AMBER.x, STROBE_AMBER.y, STROBE_AMBER.z],
    roughness: 0.2,
    metallic: 0.1,
    emission: [5.5, 2.2, 0.1],
  });

  // Scratch quaternions to guarantee zero frame-loop allocations
  const qYaw = quat.create();
  const qPitch = quat.create();
  const qRoll = quat.create();
  const qTmp = quat.create();
  const qBody = quat.create();
  const qSteer = quat.create();
  const qSpin = quat.create();
  const qWheel = quat.create();

  return {
    instances: roverInstances,
    renderer: roverInstances.renderer(),

    update(rover: AmphibiousRover) {
      // Compose chassis orientation: yaw (Y) * pitch (X) * roll (Z)
      quat.fromAxisAngle([0, 1, 0], rover.yaw, qYaw);
      quat.fromAxisAngle([1, 0, 0], rover.pitch, qPitch);
      quat.fromAxisAngle([0, 0, 1], rover.roll, qRoll);
      quat.mul(qYaw, qPitch, qTmp);
      quat.mul(qTmp, qRoll, qBody);

      roverInstances.write(chassisId, {
        position: [rover.x, rover.y, rover.z],
        rotation: [qBody[0], qBody[1], qBody[2], qBody[3]],
      });

      const wScaleX = rover.tireMode.visualWidthScale;
      const wScaleY = rover.tireMode.visualHeightScale;

      for (let i = 0; i < 6; i++) {
        const w = rover.wheels[i];
        quat.fromAxisAngle([0, 1, 0], w.steerAngle, qSteer);
        quat.fromAxisAngle([1, 0, 0], w.spinAngle, qSpin);
        quat.mul(qBody, qSteer, qTmp);
        quat.mul(qTmp, qSpin, qWheel);

        roverInstances.write(wheelIds[i], {
          position: [w.worldX, w.worldY, w.worldZ],
          rotation: [qWheel[0], qWheel[1], qWheel[2], qWheel[3]],
          scale: [wScaleX, wScaleY, wScaleY],
        });
      }

      // Roof amber strobe beacon seated cleanly on the roof rack
      const [sx, sy, sz] = rover.localToWorld(0, 1.94, 0.18);
      const pulse = 0.4 + 0.6 * Math.pow(Math.max(0, Math.sin(rover.strobePhase)), 4);
      roverInstances.write(strobeId, {
        position: [sx, sy, sz],
        rotation: [qBody[0], qBody[1], qBody[2], qBody[3]],
        emission: [8.0 * pulse, 3.2 * pulse, 0.15 * pulse],
      });
    },

    flush(target: Parameters<typeof roverInstances.flush>[0]) {
      roverInstances.flush(target);
    },

    destroy() {
      roverInstances.destroy();
    },
  };
}
