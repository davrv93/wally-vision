import * as THREE from "three";
import type { Bbox } from "../types";

export interface SyntheticOptions {
  seed: number;
  nDistractors: number;
  nTargets: number;
  absent: boolean;
  width: number;
  height: number;
  rotation: number;
  lighting: number;
  scaleVariation: number;
  noise: number;
  blur: number;
  occlusion: number;
  similar: number;
}

export interface SyntheticObject {
  class: "wally" | "distractor";
  kind: string;
  bbox: Bbox;
  similar: boolean;
  occluded: boolean;
}

export interface SyntheticScene {
  sceneCanvas: HTMLCanvasElement;
  targetCanvas: HTMLCanvasElement;
  labels: {
    schema: string;
    seed: number;
    image_width: number;
    image_height: number;
    n_distractors: number;
    n_targets: number;
    absent: boolean;
    targets: Array<{ class: "wally"; bbox: Bbox }>;
    objects: SyntheticObject[];
    provenance: string;
  };
  targetBoxes: Bbox[];
  renderMs: number;
  fallback: boolean;
}

const PALETTE = [
  "#e8c45c",
  "#4ca7d9",
  "#ee8a50",
  "#66ba78",
  "#cd6991",
  "#987ac8",
  "#e6e6e1",
  "#586076",
  "#ce4b44",
  "#5dbeb9",
  "#f4ae42",
  "#a7c454",
];

function mulberry32(seed: number) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function pick<T>(rng: () => number, arr: T[]): T {
  return arr[Math.floor(rng() * arr.length) % arr.length];
}

function shade(hex: string, amount: number): string {
  const n = parseInt(hex.replace("#", ""), 16);
  const r = Math.max(0, Math.min(255, ((n >> 16) & 255) + amount));
  const g = Math.max(0, Math.min(255, ((n >> 8) & 255) + amount));
  const b = Math.max(0, Math.min(255, (n & 255) + amount));
  return `rgb(${r},${g},${b})`;
}

function roundRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
  fill: string,
) {
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, r);
  ctx.fillStyle = fill;
  ctx.fill();
}

function drawObjectTexture(kind: string, color: string, rng: () => number, similar = false): HTMLCanvasElement {
  const canvas = document.createElement("canvas");
  canvas.width = 128;
  canvas.height = 128;
  const ctx = canvas.getContext("2d")!;
  ctx.clearRect(0, 0, 128, 128);
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  const accent = shade(color, -38);
  const light = "#f2f2e8";
  const outline = "rgba(20,26,28,0.55)";
  if (kind === "character") {
    const hat = similar && rng() < 0.7 ? "#b42e33" : shade(color, 25);
    const shirt = similar ? "#b42e33" : shade(color, 8);
    // legs
    roundRect(ctx, 43, 84, 13, 27, 4, "#48527c");
    roundRect(ctx, 71, 84, 13, 27, 4, "#48527c");
    ctx.fillStyle = "#2e2723";
    ctx.beginPath();
    ctx.ellipse(49, 111, 11, 6, 0, 0, Math.PI * 2);
    ctx.ellipse(78, 111, 11, 6, 0, 0, Math.PI * 2);
    ctx.fill();
    // torso
    roundRect(ctx, 34, 48, 59, 43, 9, shirt);
    if (similar) {
      for (let y = 54; y < 90; y += 12) {
        ctx.fillStyle = light;
        ctx.fillRect(34, y, 59, 6);
      }
    }
    ctx.strokeStyle = outline;
    ctx.lineWidth = 2;
    ctx.strokeRect(34, 48, 59, 43);
    // arms
    ctx.strokeStyle = "#d6a47a";
    ctx.lineWidth = 10;
    ctx.beginPath();
    ctx.moveTo(33, 54);
    ctx.lineTo(20, 84);
    ctx.moveTo(95, 54);
    ctx.lineTo(104, 82);
    ctx.stroke();
    // head
    ctx.fillStyle = "#d6a47a";
    ctx.beginPath();
    ctx.arc(64, 32, 19, 0, Math.PI * 2);
    ctx.fill();
    // hat
    ctx.fillStyle = hat;
    ctx.beginPath();
    ctx.arc(64, 18, 20, Math.PI, 0);
    ctx.fill();
    ctx.fillRect(44, 16, 40, 7);
    if (similar) {
      ctx.fillStyle = light;
      ctx.fillRect(44, 16, 40, 3);
    }
    ctx.fillStyle = "#f4f1e8";
    ctx.beginPath();
    ctx.arc(64, 7, 7, 0, Math.PI * 2);
    ctx.fill();
    // glasses
    ctx.strokeStyle = "#25252a";
    ctx.lineWidth = 2.4;
    for (const dx of [-8, 8]) {
      ctx.beginPath();
      ctx.arc(64 + dx, 31, 6.5, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.beginPath();
    ctx.moveTo(58, 31);
    ctx.lineTo(70, 31);
    ctx.stroke();
    ctx.strokeStyle = "#704834";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(64, 40, 7, 0.2, Math.PI - 0.2);
    ctx.stroke();
  } else if (kind === "backpack") {
    roundRect(ctx, 30, 35, 68, 72, 21, color);
    roundRect(ctx, 26, 28, 76, 17, 8, accent);
    roundRect(ctx, 48, 78, 32, 13, 5, accent);
    ctx.strokeStyle = "rgba(255,255,255,0.45)";
    ctx.lineWidth = 5;
    ctx.beginPath();
    ctx.moveTo(40, 52);
    ctx.quadraticCurveTo(64, 38, 88, 52);
    ctx.stroke();
    ctx.fillStyle = "#262b31";
    ctx.beginPath();
    ctx.arc(64, 58, 5, 0, Math.PI * 2);
    ctx.fill();
  } else if (kind === "vehicle") {
    roundRect(ctx, 12, 58, 104, 31, 8, color);
    roundRect(ctx, 30, 37, 58, 25, 7, accent);
    ctx.fillStyle = "#d8eef3";
    ctx.fillRect(36, 42, 19, 14);
    ctx.fillRect(61, 42, 19, 14);
    for (const cx of [33, 94]) {
      ctx.fillStyle = "#282c30";
      ctx.beginPath();
      ctx.arc(cx, 92, 14, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#b7bcc0";
      ctx.beginPath();
      ctx.arc(cx, 92, 6, 0, Math.PI * 2);
      ctx.fill();
    }
  } else if (kind === "jar") {
    roundRect(ctx, 37, 33, 54, 78, 12, color);
    roundRect(ctx, 42, 20, 44, 18, 5, accent);
    roundRect(ctx, 42, 54, 44, 20, 3, "#f1eee3");
    ctx.fillStyle = accent;
    ctx.beginPath();
    ctx.arc(64, 64, 8, 0, Math.PI * 2);
    ctx.fill();
  } else if (kind === "tool") {
    ctx.strokeStyle = accent;
    ctx.lineWidth = 13;
    ctx.beginPath();
    ctx.moveTo(35, 103);
    ctx.lineTo(86, 27);
    ctx.stroke();
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(28, 111, 17, 0, Math.PI * 2);
    ctx.fill();
    ctx.beginPath();
    ctx.ellipse(93, 21, 20, 12, 0.55, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#f2eee2";
    ctx.fillRect(83, 17, 12, 7);
  } else {
    roundRect(ctx, 15, 39, 98, 31, 6, color);
    roundRect(ctx, 20, 70, 12, 38, 3, accent);
    roundRect(ctx, 96, 70, 12, 38, 3, accent);
    roundRect(ctx, 8, 31, 112, 10, 4, accent);
    roundRect(ctx, 28, 18, 8, 22, 3, color);
    roundRect(ctx, 92, 18, 8, 22, 3, color);
  }
  return canvas;
}

function makeTargetTexture(): HTMLCanvasElement {
  const canvas = document.createElement("canvas");
  canvas.width = 256;
  canvas.height = 256;
  const ctx = canvas.getContext("2d")!;
  ctx.clearRect(0, 0, 256, 256);
  // legs
  ctx.fillStyle = "#48527c";
  ctx.fillRect(100, 190, 22, 42);
  ctx.fillRect(134, 190, 22, 42);
  ctx.fillStyle = "#2b2624";
  ctx.beginPath();
  ctx.ellipse(108, 232, 19, 10, 0, 0, Math.PI * 2);
  ctx.ellipse(147, 232, 19, 10, 0, 0, Math.PI * 2);
  ctx.fill();
  // torso
  const tx = 78;
  const ty = 128;
  const tw = 100;
  const th = 72;
  ctx.fillStyle = "#f2efe6";
  ctx.fillRect(tx, ty, tw, th);
  ctx.fillStyle = "#b42e33";
  for (let y = ty; y < ty + th; y += 18) ctx.fillRect(tx, y, tw, 9);
  ctx.strokeStyle = "#232326";
  ctx.lineWidth = 3;
  ctx.strokeRect(tx, ty, tw, th);
  // checker scarf
  for (let row = 0; row < 2; row++) {
    for (let col = 0; col < 10; col++) {
      ctx.fillStyle = (row + col) % 2 ? "#202f7a" : "#e8c42e";
      ctx.fillRect(80 + col * 10, 118 + row * 10, 10, 10);
    }
  }
  // star
  ctx.fillStyle = "#f0cf2e";
  ctx.strokeStyle = "#2a2b22";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  for (let i = 0; i < 10; i++) {
    const r = i % 2 === 0 ? 24 : 10;
    const a = -Math.PI / 2 + (i * Math.PI) / 5;
    const px = 128 + Math.cos(a) * r;
    const py = 160 + Math.sin(a) * r;
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.closePath();
  ctx.fill();
  ctx.stroke();
  // arms
  ctx.strokeStyle = "#86a7cc";
  ctx.lineWidth = 18;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(84, 137);
  ctx.lineTo(53, 184);
  ctx.moveTo(172, 137);
  ctx.lineTo(195, 180);
  ctx.stroke();
  // cane
  ctx.strokeStyle = "#3d2c22";
  ctx.lineWidth = 6;
  ctx.beginPath();
  ctx.moveTo(210, 166);
  ctx.lineTo(219, 235);
  ctx.arc(204, 162, 17, 2.6, 5.6);
  ctx.stroke();
  // head
  ctx.fillStyle = "#87a8cc";
  ctx.beginPath();
  ctx.ellipse(128, 80, 38, 40, 0, 0, Math.PI * 2);
  ctx.fill();
  // hat
  ctx.fillStyle = "#b42e33";
  ctx.beginPath();
  ctx.ellipse(128, 49, 46, 28, 0, Math.PI, 0);
  ctx.fill();
  ctx.fillStyle = "#f2efe6";
  ctx.fillRect(82, 44, 92, 13);
  ctx.beginPath();
  ctx.arc(128, 22, 16, 0, Math.PI * 2);
  ctx.fill();
  // glasses
  ctx.strokeStyle = "#26262a";
  ctx.lineWidth = 5;
  for (const dx of [-16, 16]) {
    ctx.beginPath();
    ctx.arc(128 + dx, 80, 13, 0, Math.PI * 2);
    ctx.stroke();
  }
  ctx.beginPath();
  ctx.moveTo(115, 80);
  ctx.lineTo(141, 80);
  ctx.stroke();
  // smile
  ctx.strokeStyle = "#5c3a2e";
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.arc(128, 99, 14, 0.2, Math.PI - 0.2);
  ctx.stroke();
  return canvas;
}

function drawBackground(width: number, height: number, rng: () => number): HTMLCanvasElement {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d")!;
  const grad = ctx.createLinearGradient(0, 0, width, height);
  grad.addColorStop(0, "#c7cec4");
  grad.addColorStop(0.55, "#d6d5c8");
  grad.addColorStop(1, "#c3c9bf");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, width, height);
  ctx.strokeStyle = "rgba(73,92,91,0.10)";
  ctx.lineWidth = 1;
  const step = 48;
  for (let x = 0; x < width; x += step) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, height);
    ctx.stroke();
  }
  for (let y = 0; y < height; y += step) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
    ctx.stroke();
  }
  for (let i = 0; i < 12; i++) {
    ctx.beginPath();
    ctx.fillStyle = `rgba(${100 + rng() * 70},${130 + rng() * 60},${120 + rng() * 80},0.055)`;
    ctx.arc(rng() * width, rng() * height, 50 + rng() * 190, 0, Math.PI * 2);
    ctx.fill();
  }
  return canvas;
}

function makeVariants(rng: () => number) {
  const kinds = ["character", "backpack", "vehicle", "jar", "tool", "furniture"];
  const variants: Array<{ kind: string; canvas: HTMLCanvasElement; similar: boolean }> = [];
  for (const kind of kinds) {
    for (let i = 0; i < 5; i++) {
      const color = pick(rng, PALETTE);
      variants.push({ kind, canvas: drawObjectTexture(kind, color, rng), similar: false });
    }
  }
  for (let i = 0; i < 4; i++) {
    variants.push({ kind: "character", canvas: drawObjectTexture("character", "#a6393b", rng, true), similar: true });
  }
  return variants;
}

function addNoiseAndVignette(source: HTMLCanvasElement, options: SyntheticOptions, rng: () => number) {
  const canvas = document.createElement("canvas");
  canvas.width = source.width;
  canvas.height = source.height;
  const ctx = canvas.getContext("2d")!;
  if (options.blur > 0) ctx.filter = `blur(${options.blur}px)`;
  ctx.drawImage(source, 0, 0);
  ctx.filter = "none";
  if (options.noise > 0) {
    const tile = document.createElement("canvas");
    tile.width = 128;
    tile.height = 128;
    const tctx = tile.getContext("2d")!;
    const img = tctx.createImageData(128, 128);
    for (let i = 0; i < img.data.length; i += 4) {
      const v = Math.floor(128 + (rng() - 0.5) * 255);
      img.data[i] = v;
      img.data[i + 1] = v;
      img.data[i + 2] = v;
      img.data[i + 3] = 255;
    }
    tctx.putImageData(img, 0, 0);
    ctx.save();
    ctx.globalAlpha = Math.min(0.14, options.noise * 0.012);
    ctx.globalCompositeOperation = "overlay";
    const pattern = ctx.createPattern(tile, "repeat");
    if (pattern) {
      ctx.fillStyle = pattern;
      ctx.fillRect(0, 0, canvas.width, canvas.height);
    }
    ctx.restore();
  }
  const vignette = ctx.createRadialGradient(
    canvas.width / 2,
    canvas.height / 2,
    Math.min(canvas.width, canvas.height) * 0.25,
    canvas.width / 2,
    canvas.height / 2,
    Math.max(canvas.width, canvas.height) * 0.78,
  );
  vignette.addColorStop(0, "rgba(16,28,30,0)");
  vignette.addColorStop(1, "rgba(16,28,30,0.25)");
  ctx.fillStyle = vignette;
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  return canvas;
}

export function generateSyntheticScene(
  canvas: HTMLCanvasElement,
  options: SyntheticOptions,
): SyntheticScene {
  const t0 = performance.now();
  const rng = mulberry32(options.seed);
  const width = options.width;
  const height = options.height;
  const renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    alpha: false,
    preserveDrawingBuffer: true,
  });
  renderer.setPixelRatio(1);
  renderer.setSize(width, height, false);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.95 + options.lighting * 0.25;

  const scene = new THREE.Scene();
  const camera = new THREE.OrthographicCamera(-width / 2, width / 2, height / 2, -height / 2, 0.1, 1000);
  camera.position.set(0, 0, 300);
  camera.lookAt(0, 0, 0);

  const ambient = new THREE.AmbientLight(0xffffff, 1.3 - options.lighting * 0.85);
  scene.add(ambient);
  const sun = new THREE.DirectionalLight(0xfff4df, 1.1 + options.lighting);
  sun.position.set(-1, 2, 3);
  scene.add(sun);
  const cool = new THREE.DirectionalLight(0xb8d4dd, 0.3);
  cool.position.set(2, -1, 1);
  scene.add(cool);

  const bgCanvas = drawBackground(width, height, rng);
  const bgTexture = new THREE.CanvasTexture(bgCanvas);
  bgTexture.colorSpace = THREE.SRGBColorSpace;
  const bgMesh = new THREE.Mesh(
    new THREE.PlaneGeometry(width, height),
    new THREE.MeshBasicMaterial({ map: bgTexture, depthWrite: false }),
  );
  bgMesh.position.set(0, 0, -50);
  scene.add(bgMesh);

  const variants = makeVariants(rng);
  const variantMeshes = variants.map((variant) => {
    const tex = new THREE.CanvasTexture(variant.canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 4;
    const material = new THREE.MeshLambertMaterial({
      map: tex,
      transparent: true,
      alphaTest: 0.2,
      depthWrite: true,
      side: THREE.DoubleSide,
    });
    return { ...variant, texture: tex, material };
  });

  const buckets = new Map<number, Array<{ x: number; y: number; size: number; angle: number; z: number }>>();
  variantMeshes.forEach((_, index) => buckets.set(index, []));
  const objects: SyntheticObject[] = [];
  const sizeBase = Math.min(width, height);

  // target first, keeping its position for occluders
  const targetTexture = makeTargetTexture();
  const targetTexture3D = new THREE.CanvasTexture(targetTexture);
  targetTexture3D.colorSpace = THREE.SRGBColorSpace;
  const targetMaterial = new THREE.MeshLambertMaterial({
    map: targetTexture3D,
    transparent: true,
    alphaTest: 0.18,
  });
  const targetBoxes: Bbox[] = [];
  const targetPositions: Array<{ x: number; y: number; size: number; z: number }> = [];
  const nTargets = options.absent ? 0 : Math.max(1, options.nTargets);
  for (let i = 0; i < nTargets; i++) {
    const size = Math.round(sizeBase * (0.14 + rng() * 0.055));
    const x = size / 2 + 24 + rng() * (width - size - 48);
    const y = size / 2 + 24 + rng() * (height - size - 48);
    const z = 2 + rng() * 3;
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), targetMaterial);
    mesh.scale.set(size, size, 1);
    mesh.position.set(x - width / 2, height / 2 - y, z);
    mesh.rotation.z = (rng() - 0.5) * (options.rotation * 0.35);
    scene.add(mesh);
    const bbox: Bbox = [x - size / 2, y - size / 2, x + size / 2, y + size / 2];
    targetBoxes.push(bbox);
    targetPositions.push({ x, y, size, z });
    objects.push({ class: "wally", kind: "target", bbox, similar: false, occluded: false });
  }

  const distractorCount = Math.max(0, Math.min(3000, options.nDistractors));
  for (let i = 0; i < distractorCount; i++) {
    // visually similar distractors are sampled more often if requested
    const variantIndex =
      rng() < options.similar
        ? variantMeshes.length - 1 - Math.floor(rng() * 4)
        : Math.floor(rng() * (variantMeshes.length - 4));
    const variant = variantMeshes[variantIndex];
    const size = Math.max(12, Math.round(sizeBase * (0.032 + rng() * 0.036) * (1 + (rng() - 0.5) * options.scaleVariation * 0.9)));
    let x = size / 2 + 8 + rng() * (width - size - 16);
    let y = size / 2 + 8 + rng() * (height - size - 16);
    let z = -10 + rng() * 20;
    // partial occluders around the target
    if (i < distractorCount * options.occlusion * 0.15 && targetPositions.length) {
      const target = pick(rng, targetPositions);
      x = Math.min(width - size / 2 - 4, Math.max(size / 2 + 4, target.x + (rng() - 0.5) * target.size * 0.85));
      y = Math.min(height - size / 2 - 4, Math.max(size / 2 + 4, target.y + (rng() - 0.5) * target.size * 0.85));
      z = target.z + 1 + rng() * 3;
    }
    const angle = (rng() - 0.5) * (options.rotation * 0.75);
    buckets.get(variantIndex)!.push({ x, y, size, angle, z });
    objects.push({
      class: "distractor",
      kind: variant.kind,
      bbox: [x - size / 2, y - size / 2, x + size / 2, y + size / 2],
      similar: variant.similar,
      occluded: false,
    });
  }

  const geometry = new THREE.PlaneGeometry(1, 1);
  const meshDummy = new THREE.Object3D();
  for (const [index, items] of buckets.entries()) {
    if (!items.length) continue;
    const variant = variantMeshes[index];
    const mesh = new THREE.InstancedMesh(geometry, variant.material, items.length);
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    items.forEach((item, i) => {
      meshDummy.position.set(item.x - width / 2, height / 2 - item.y, item.z);
      meshDummy.rotation.set(0, 0, item.angle);
      meshDummy.scale.set(item.size, item.size, 1);
      meshDummy.updateMatrix();
      mesh.setMatrixAt(i, meshDummy.matrix);
    });
    mesh.instanceMatrix.needsUpdate = true;
    scene.add(mesh);
  }

  // occlusion estimates from overlapping boxes, ordered by z is unavailable to labels;
  // record geometric overlap with target boxes as an approximate evaluator signal.
  for (const target of objects.filter((o) => o.class === "wally")) {
    let overlap = 0;
    for (const obj of objects) {
      if (obj === target) continue;
      const ix = Math.max(0, Math.min(target.bbox[2], obj.bbox[2]) - Math.max(target.bbox[0], obj.bbox[0]));
      const iy = Math.max(0, Math.min(target.bbox[3], obj.bbox[3]) - Math.max(target.bbox[1], obj.bbox[1]));
      if (ix * iy > 0) overlap += (ix * iy) / Math.max(1, (target.bbox[2] - target.bbox[0]) * (target.bbox[3] - target.bbox[1]));
    }
    target.occluded = overlap > 0.1;
  }

  renderer.render(scene, camera);
  const raw = document.createElement("canvas");
  raw.width = width;
  raw.height = height;
  raw.getContext("2d")!.drawImage(renderer.domElement, 0, 0);
  const processed = addNoiseAndVignette(raw, options, rng);

  // clean reference panel, no scene leakage
  const targetCanvas = document.createElement("canvas");
  targetCanvas.width = 240;
  targetCanvas.height = 240;
  const tctx = targetCanvas.getContext("2d")!;
  const tbd = tctx.createLinearGradient(0, 0, 0, 240);
  tbd.addColorStop(0, "#c6ccc1");
  tbd.addColorStop(1, "#d6d1c1");
  tctx.fillStyle = tbd;
  tctx.fillRect(0, 0, 240, 240);
  tctx.globalAlpha = 0.13;
  for (let i = 0; i < 5; i++) {
    tctx.fillStyle = PALETTE[i];
    tctx.beginPath();
    tctx.arc(rng() * 240, rng() * 240, 20 + rng() * 45, 0, Math.PI * 2);
    tctx.fill();
  }
  tctx.globalAlpha = 1;
  tctx.drawImage(targetTexture, 23, 23, 194, 194);

  renderer.dispose();
  geometry.dispose();
  bgTexture.dispose();
  targetTexture3D.dispose();
  for (const v of variantMeshes) {
    v.texture.dispose();
    v.material.dispose();
  }
  targetMaterial.dispose();

  return {
    sceneCanvas: processed,
    targetCanvas,
    labels: {
      schema: "wallyvision.synthetic.threejs.v1",
      seed: options.seed,
      image_width: width,
      image_height: height,
      n_distractors: distractorCount,
      n_targets: nTargets,
      absent: options.absent,
      targets: targetBoxes.map((bbox) => ({ class: "wally" as const, bbox })),
      objects,
      provenance: "Generador Three.js + Canvas, semilla reproducible",
    },
    targetBoxes,
    renderMs: Math.round(performance.now() - t0),
    fallback: false,
  };
}

export function cocoFromSynthetic(labels: SyntheticScene["labels"]): Record<string, unknown> {
  const classes = ["wally", "distractor"];
  return {
    info: { description: "WallyVision Three.js synthetic scene", version: "1.0", seed: labels.seed },
    images: [{ id: 1, file_name: "scene.png", width: labels.image_width, height: labels.image_height }],
    annotations: labels.objects.map((obj, i) => {
      const [x0, y0, x1, y1] = obj.bbox;
      return {
        id: i + 1,
        image_id: 1,
        category_id: classes.indexOf(obj.class) + 1,
        bbox: [Math.round(x0), Math.round(y0), Math.round(x1 - x0), Math.round(y1 - y0)],
        area: Math.round((x1 - x0) * (y1 - y0)),
        iscrowd: 0,
      };
    }),
    categories: classes.map((name, i) => ({ id: i + 1, name })),
  };
}

export function yoloFromSynthetic(labels: SyntheticScene["labels"]): string {
  const classes = ["wally", "distractor"];
  return labels.objects
    .map((obj) => {
      const [x0, y0, x1, y1] = obj.bbox;
      const cx = (x0 + x1) / 2 / labels.image_width;
      const cy = (y0 + y1) / 2 / labels.image_height;
      const w = (x1 - x0) / labels.image_width;
      const h = (y1 - y0) / labels.image_height;
      return `${classes.indexOf(obj.class)} ${cx.toFixed(6)} ${cy.toFixed(6)} ${w.toFixed(6)} ${h.toFixed(6)}`;
    })
    .join("\n");
}

export function downloadBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 2500);
}

export function canvasToBlob(canvas: HTMLCanvasElement, type = "image/png", quality = 1): Promise<Blob> {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => (blob ? resolve(blob) : reject(new Error("No se pudo exportar el canvas"))), type, quality);
  });
}
