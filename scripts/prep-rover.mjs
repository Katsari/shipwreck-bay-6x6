import { NodeIO } from '@gltf-transform/core';
import { dedup, prune, reorder } from '@gltf-transform/functions';
import { MeshoptEncoder } from 'meshoptimizer';
import fs from 'node:fs';
import path from 'node:path';

const INPUT = process.argv[2] ?? process.env.ROVER_INPUT_GLB;
if (!INPUT) {
  console.error('Usage: node scripts/prep-rover.mjs <path-to-source.glb>');
  console.error('   or: ROVER_INPUT_GLB=<path-to-source.glb> npm run prep:rover');
  process.exit(1);
}
const OUTPUT = path.resolve(import.meta.dirname, '../public/models/rover-6x6.glb');

// Raw model units: ~4.57 wide x 9.62 long, front is -Z, wheel bottoms at y ~ -0.08.
// Target: real-world metres (~2.65 m wide x 5.58 m long), front is +Z (kit convention), wheel bottoms at y = 0.
const SCALE = 0.58;
const Y_OFFSET = 0.08;

// Raw axle centers (before scaling & 180-deg Y flip).
// After 180-deg Y flip: (x, y, z) -> (-x, y, -z), so raw right (+X) becomes left (-X), raw front (-Z) becomes +Z.
const WHEELS = [
  { name: 'wheel_fl', raw: [1.65, 0.85, -3.92], rims: ['polySurface412', 'polySurface448', 'polySurface450', 'polySurface451'] },
  { name: 'wheel_fr', raw: [-1.65, 0.85, -3.92], rims: ['polySurface428', 'polySurface430', 'polySurface431'] },
  { name: 'wheel_ml', raw: [1.65, 0.85, 0.13], rims: ['polySurface414', 'polySurface444', 'polySurface446', 'polySurface447'] },
  { name: 'wheel_mr', raw: [-1.65, 0.85, 0.13], rims: ['polySurface432', 'polySurface434', 'polySurface435'] },
  { name: 'wheel_rl', raw: [1.65, 0.85, 2.18], rims: ['polySurface415', 'polySurface440', 'polySurface442', 'polySurface443'] },
  { name: 'wheel_rr', raw: [-1.65, 0.85, 2.18], rims: ['polySurface436', 'polySurface438', 'polySurface439'] },
];

function nearestWheelIndex(x, z) {
  let best = 0;
  let bestDist = Infinity;
  for (let i = 0; i < WHEELS.length; i++) {
    const dx = x - WHEELS[i].raw[0];
    const dz = z - WHEELS[i].raw[2];
    const d = dx * dx + dz * dz;
    if (d < bestDist) {
      bestDist = d;
      best = i;
    }
  }
  return best;
}

function transformPos(x, y, z) {
  // 180 deg around Y, shift Y so tires touch 0, scale to metres
  return [-x * SCALE, (y + Y_OFFSET) * SCALE, -z * SCALE];
}

function transformNormal(nx, ny, nz) {
  return [-nx, ny, -nz];
}

function transformPrimitive(prim, pivot = [0, 0, 0]) {
  const posAcc = prim.getAttribute('POSITION');
  if (posAcc) {
    const arr = posAcc.getArray().slice();
    for (let i = 0; i < arr.length; i += 3) {
      const [x, y, z] = transformPos(arr[i], arr[i + 1], arr[i + 2]);
      arr[i] = x - pivot[0];
      arr[i + 1] = y - pivot[1];
      arr[i + 2] = z - pivot[2];
    }
    posAcc.setArray(arr);
  }
  const normAcc = prim.getAttribute('NORMAL');
  if (normAcc) {
    const arr = normAcc.getArray().slice();
    for (let i = 0; i < arr.length; i += 3) {
      const [nx, ny, nz] = transformNormal(arr[i], arr[i + 1], arr[i + 2]);
      arr[i] = nx;
      arr[i + 1] = ny;
      arr[i + 2] = nz;
    }
    normAcc.setArray(arr);
  }
}

function splitTirePrimitive(doc, prim) {
  const posAcc = prim.getAttribute('POSITION');
  const normAcc = prim.getAttribute('NORMAL');
  const uvAcc = prim.getAttribute('TEXCOORD_0');
  const idxAcc = prim.getIndices();
  const pos = posAcc.getArray();
  const norm = normAcc ? normAcc.getArray() : null;
  const uv = uvAcc ? uvAcc.getArray() : null;
  const idx = idxAcc ? idxAcc.getArray() : null;

  const buckets = WHEELS.map(() => ({
    vertMap: new Map(),
    pos: [],
    norm: [],
    uv: [],
    idx: [],
  }));

  const triCount = idx ? idx.length / 3 : pos.length / 9;
  for (let t = 0; t < triCount; t++) {
    const i0 = idx ? idx[t * 3] : t * 3;
    const i1 = idx ? idx[t * 3 + 1] : t * 3 + 1;
    const i2 = idx ? idx[t * 3 + 2] : t * 3 + 2;
    const cx = (pos[i0 * 3] + pos[i1 * 3] + pos[i2 * 3]) / 3;
    const cz = (pos[i0 * 3 + 2] + pos[i1 * 3 + 2] + pos[i2 * 3 + 2]) / 3;
    const wIdx = nearestWheelIndex(cx, cz);
    const b = buckets[wIdx];

    for (const vi of [i0, i1, i2]) {
      let mapped = b.vertMap.get(vi);
      if (mapped === undefined) {
        mapped = b.pos.length / 3;
        b.vertMap.set(vi, mapped);
        b.pos.push(pos[vi * 3], pos[vi * 3 + 1], pos[vi * 3 + 2]);
        if (norm) b.norm.push(norm[vi * 3], norm[vi * 3 + 1], norm[vi * 3 + 2]);
        if (uv) b.uv.push(uv[vi * 2], uv[vi * 2 + 1]);
      }
      b.idx.push(mapped);
    }
  }

  const mat = prim.getMaterial();
  const buf = doc.getRoot().listBuffers()[0];

  return buckets.map((b, wIdx) => {
    const newPrim = doc.createPrimitive();
    if (mat) newPrim.setMaterial(mat);
    const pAcc = doc.createAccessor(`${WHEELS[wIdx].name}_pos`).setType('VEC3').setArray(new Float32Array(b.pos)).setBuffer(buf);
    newPrim.setAttribute('POSITION', pAcc);
    if (norm) {
      const nAcc = doc.createAccessor(`${WHEELS[wIdx].name}_norm`).setType('VEC3').setArray(new Float32Array(b.norm)).setBuffer(buf);
      newPrim.setAttribute('NORMAL', nAcc);
    }
    if (uv) {
      const uAcc = doc.createAccessor(`${WHEELS[wIdx].name}_uv`).setType('VEC2').setArray(new Float32Array(b.uv)).setBuffer(buf);
      newPrim.setAttribute('TEXCOORD_0', uAcc);
    }
    const indAcc = doc.createAccessor(`${WHEELS[wIdx].name}_idx`).setType('SCALAR').setArray(new Uint32Array(b.idx)).setBuffer(buf);
    newPrim.setIndices(indAcc);
    return newPrim;
  });
}

async function main() {
  await MeshoptEncoder.ready;
  const io = new NodeIO();
  const doc = await io.read(INPUT);
  const root = doc.getRoot();
  const scene = root.listScenes()[0];

  // Collect all mesh-bearing nodes in the scene
  const rimSet = new Map();
  for (let i = 0; i < WHEELS.length; i++) {
    for (const r of WHEELS[i].rims) rimSet.set(r, i);
  }

  const wheelMeshes = WHEELS.map(() => []);
  const chassisMeshes = [];

  function collect(node, parentWheelIdx = -1) {
    const name = node.getName();
    const wIdx = rimSet.has(name) ? rimSet.get(name) : parentWheelIdx;
    const mesh = node.getMesh();
    if (mesh) {
      if (mesh.getName() === 'polySurface445_phongE2_0') {
        for (const prim of mesh.listPrimitives()) {
          const splitPrims = splitTirePrimitive(doc, prim);
          for (let i = 0; i < splitPrims.length; i++) {
            const m = doc.createMesh(`${WHEELS[i].name}_tire`).addPrimitive(splitPrims[i]);
            wheelMeshes[i].push(m);
          }
        }
      } else if (wIdx >= 0) {
        wheelMeshes[wIdx].push(mesh);
      } else {
        chassisMeshes.push(mesh);
      }
    }
    for (const child of node.listChildren()) collect(child, wIdx);
  }

  for (const child of scene.listChildren()) collect(child);

  // Clear old scene hierarchy and rebuild clean root -> chassis + 6 pivoted wheel nodes
  for (const child of [...scene.listChildren()]) {
    scene.removeChild(child);
  }

  const chassisNode = doc.createNode('chassis');
  for (const mesh of chassisMeshes) {
    for (const prim of mesh.listPrimitives()) {
      transformPrimitive(prim, [0, 0, 0]);
    }
    const n = doc.createNode(mesh.getName()).setMesh(mesh);
    chassisNode.addChild(n);
  }
  scene.addChild(chassisNode);

  const wheelSummary = [];
  // Measure all 6 wheel centers first; use the straight middle wheels' geometry (indices 2 & 3)
  // for the front wheels (indices 0 & 1) because the raw Sketchfab export had pre-steered front wheels.
  const wheelPivots = [];
  const wheelRadii = [];
  const wheelWidths = [];
  for (let i = 0; i < WHEELS.length; i++) {
    let min = [Infinity, Infinity, Infinity];
    let max = [-Infinity, -Infinity, -Infinity];
    for (const mesh of wheelMeshes[i]) {
      for (const prim of mesh.listPrimitives()) {
        const arr = prim.getAttribute('POSITION').getArray();
        for (let k = 0; k < arr.length; k += 3) {
          const p = transformPos(arr[k], arr[k + 1], arr[k + 2]);
          for (let a = 0; a < 3; a++) {
            if (p[a] < min[a]) min[a] = p[a];
            if (p[a] > max[a]) max[a] = p[a];
          }
        }
      }
    }
    wheelPivots.push([(min[0] + max[0]) / 2, (min[1] + max[1]) / 2, (min[2] + max[2]) / 2]);
    wheelRadii.push((max[1] - min[1]) / 2);
    wheelWidths.push(max[0] - min[0]);
  }

  // Transform middle & rear wheel meshes (2..5) into their own local axle space
  for (let i = 2; i < WHEELS.length; i++) {
    const pivot = wheelPivots[i];
    for (const mesh of wheelMeshes[i]) {
      for (const prim of mesh.listPrimitives()) {
        transformPrimitive(prim, pivot);
      }
    }
  }

  // Build all 6 wheel nodes: front-left reuses straight mid-left meshes, front-right reuses straight mid-right meshes
  for (let i = 0; i < WHEELS.length; i++) {
    const w = WHEELS[i];
    const pivot = wheelPivots[i];
    const sourceIdx = i === 0 ? 2 : i === 1 ? 3 : i;
    const wheelNode = doc.createNode(w.name).setTranslation(pivot);
    for (const mesh of wheelMeshes[sourceIdx]) {
      const n = doc.createNode(`${w.name}_${mesh.getName()}`).setMesh(mesh);
      wheelNode.addChild(n);
    }
    scene.addChild(wheelNode);
    wheelSummary.push({
      name: w.name,
      pivot: pivot.map((v) => +v.toFixed(3)),
      radius: +wheelRadii[sourceIdx].toFixed(3),
      width: +wheelWidths[sourceIdx].toFixed(3),
    });
  }

  // Ensure materials have sane metallic/roughness defaults for PBR
  for (const mat of root.listMaterials()) {
    if (mat.getMetallicFactor() === 1 && !mat.getMetallicRoughnessTexture()) {
      mat.setMetallicFactor(0.15);
      mat.setRoughnessFactor(0.55);
    }
  }

  // Optimize vertex cache and clean unused data with meshoptimizer
  await doc.transform(
    dedup(),
    prune(),
    reorder({ encoder: MeshoptEncoder }),
  );

  fs.mkdirSync(path.dirname(OUTPUT), { recursive: true });
  await io.write(OUTPUT, doc);
  const sizeMB = (fs.statSync(OUTPUT).size / (1024 * 1024)).toFixed(2);
  console.log(`Wrote ${OUTPUT} (${sizeMB} MB)`);
  console.log('Wheels:', JSON.stringify(wheelSummary, null, 2));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
