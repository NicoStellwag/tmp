import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { lutTexture, loadBinary, volumeTexture, makeRenderer, observeVisibility, fitRenderer } from "./common.js";

const SLICE_VERTEX = /* glsl */ `
uniform mat4 uPlaneToObject;
out vec3 vTex;
void main() {
  vTex = (uPlaneToObject * vec4(position, 1.0)).xyz + 0.5;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`;

// one orthogonal slice through the fixed ct; the moving mri is warped on the fly with the
// displacement of the current iterate, so every frame shows the solver's actual state.
const SLICE_FRAGMENT = /* glsl */ `
precision highp float;
precision highp sampler3D;
uniform sampler3D uFixed;
uniform sampler3D uMoving;
uniform sampler3D uDisplacement;
uniform sampler3D uPmi;
uniform sampler2D uLut;
uniform vec3 uDims;
uniform vec3 uDispTile;
uniform vec2 uDispGrid;
uniform vec2 uDispDecode;
uniform vec3 uPmiTile;
uniform vec2 uPmiGrid;
uniform vec2 uPmiLattice;
uniform vec2 uRange;
uniform float uFrame0;
uniform float uFrame1;
uniform float uMix;
uniform int uMode;
uniform float uChecker;
in vec3 vTex;
out vec4 outColor;

vec3 tiled(vec3 local, vec3 tile, vec2 grid, float frame) {
  float fx = mod(frame, grid.x);
  float fz = floor(frame / grid.x);
  vec3 c = clamp(local * tile, vec3(0.5), tile - 0.5);
  return vec3((fx * tile.x + c.x) / (tile.x * grid.x), c.y / tile.y, (fz * tile.z + c.z) / (tile.z * grid.y));
}

vec3 displacement(float frame) {
  vec3 raw = texture(uDisplacement, tiled(vTex, uDispTile, uDispGrid, frame)).rgb;
  return uDispDecode.x + raw * uDispDecode.y;
}

float pmi(float frame, vec3 lattice) {
  float q = texture(uPmi, tiled((lattice + 0.5) / uPmiTile, uPmiTile, uPmiGrid, frame)).r;
  return mix(uRange.x, uRange.y, (q * 255.0 - 1.0) / 254.0);
}

void main() {
  float ct = texture(uFixed, vTex).r;
  vec3 u = mix(displacement(uFrame0), displacement(uFrame1), uMix);
  vec3 q = vTex + u / uDims;
  bool inside = all(greaterThanEqual(q, vec3(0.0))) && all(lessThanEqual(q, vec3(1.0)));
  float mr = inside ? texture(uMoving, q).r : 0.0;
  vec3 color = vec3(ct);
  if (uMode == 1) color = vec3(mr) * vec3(1.0, 0.86, 0.72);
  if (uMode == 2) {
    vec3 cell = floor(vTex * uDims / uChecker);
    bool odd = mod(cell.x + cell.y + cell.z, 2.0) > 0.5;
    color = odd ? vec3(mr) * vec3(1.0, 0.86, 0.72) : vec3(ct);
  }
  if (uMode == 3) {
    vec3 voxel = vTex * uDims - 0.5;
    vec3 lattice = (voxel - uPmiLattice.x) / uPmiLattice.y;
    vec3 margin = min(lattice + 0.5, uPmiTile - 0.5 - lattice);
    float valid = clamp(min(min(margin.x, margin.y), margin.z) + 0.5, 0.0, 1.0);
    float value = mix(pmi(uFrame0, lattice), pmi(uFrame1, lattice), uMix);
    vec3 lut = texture(uLut, vec2((value - uRange.x) / (uRange.y - uRange.x), 0.5)).rgb;
    // only colour where both the fixed and the warped moving image have signal, e.g. not the air
    // around the body or outside the ultrasound cone.
    float tissue = smoothstep(0.04, 0.12, ct) * smoothstep(0.02, 0.08, mr);
    color = mix(vec3(ct) * 0.6, mix(vec3(ct), lut, 0.8), valid * tissue);
  }
  outColor = vec4(color, 0.96);
}`;

const ORGAN_COLORS = { 1: 0xe8a33d, 2: 0x8f7cf0, 3: 0x4cc9f0, 4: 0x4cc9f0 };

function voxelToWorld(voxelToRas) {
  const column = (i) => new THREE.Vector3(-voxelToRas[0][i], voxelToRas[2][i], voxelToRas[1][i]);
  return [column(0), column(1), column(2)];
}

async function inflate(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`failed to load ${url}: ${response.status}`);
  if (!url.endsWith(".gz")) return response.arrayBuffer();
  return new Response(response.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
}

function sparkline(svg, values, color) {
  svg.replaceChildren();
  const w = 300, h = 64;
  const lo = Math.min(...values), hi = Math.max(...values);
  const pad = 0.08 * (hi - lo || 1);
  const points = values.map((v, i) => `${(i / (values.length - 1)) * w},${h - ((v - lo + pad) / (hi - lo + 2 * pad)) * h}`);
  const path = document.createElementNS("http://www.w3.org/2000/svg", "polyline");
  path.setAttribute("points", points.join(" "));
  path.setAttribute("fill", "none");
  path.setAttribute("stroke", color);
  path.setAttribute("stroke-width", "2");
  path.setAttribute("vector-effect", "non-scaling-stroke");
  svg.appendChild(path);
}

const ORIENTATIONS = {
  axial: [[1, 0, 0], [0, 1, 0], [0, 0, 1], 2],
  coronal: [[1, 0, 0], [0, 0, 1], [0, -1, 0], 1],
  sagittal: [[0, 1, 0], [0, 0, 1], [1, 0, 0], 0],
};

// landmark error colour: green at 0 mm, red at 10 mm and beyond.
function errorColor(mm, target) {
  return target.setHSL(Math.max(0, 0.33 * (1 - mm / 10)), 0.85, 0.5);
}

export class RegistrationViewer {
  constructor(root, manifest, dataUrl) {
    this.root = root;
    this.datasets = manifest.registrations;
    this.dataUrl = dataUrl;
    this.cache = new Map();
    this.time = 0;
    this.playing = true;
    this.visible = false;
    this.mode = 3;
    this.lastTick = performance.now();
    this.lut = lutTexture();

    this.canvas = root.querySelector("canvas.volume");
    this.renderer = makeRenderer(this.canvas);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(30, 1, 1, 8000);
    this.controls = new OrbitControls(this.camera, this.canvas);
    this.controls.enableDamping = true;
    this.controls.autoRotate = true;
    this.controls.autoRotateSpeed = 0.5;
    this.canvas.addEventListener("pointerdown", () => (this.controls.autoRotate = false));
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x223344, 1.1));
    const key = new THREE.DirectionalLight(0xffffff, 1.6);
    key.position.set(300, 400, 500);
    this.scene.add(key);
    const rim = new THREE.DirectionalLight(0x88aaff, 0.6);
    rim.position.set(-400, -100, -300);
    this.scene.add(rim);
    this.content = new THREE.Group();
    this.scene.add(this.content);

    this.bindControls();
    observeVisibility(this.canvas, (visible) => {
      this.visible = visible;
      if (visible) {
        this.lastTick = performance.now();
        this.loop();
      }
    });
    this.select(this.datasets[0].name);
  }

  async load(info) {
    if (this.cache.has(info.name)) return this.cache.get(info.name);
    const [X, Y, Z] = info.shape_xyz;
    const n = X * Y * Z;
    const d = info.displacement;
    const p = info.pmi;
    const [volumes, displacement, pmi, annotations] = await Promise.all([
      inflate(`${this.dataUrl}/${info.volumes}`),
      inflate(`${this.dataUrl}/${d.file}`),
      inflate(`${this.dataUrl}/${p.file}`),
      inflate(`${this.dataUrl}/${info.annotations.file}`),
    ]);
    const bytes = new Uint8Array(volumes);
    const data = {
      fixed: volumeTexture(bytes.subarray(0, n), X, Y, Z, THREE.RedFormat, THREE.UnsignedByteType),
      moving: volumeTexture(bytes.subarray(n, 2 * n), X, Y, Z, THREE.RedFormat, THREE.UnsignedByteType),
      displacement: volumeTexture(new Uint8Array(displacement), d.tile[0] * d.grid[0], d.tile[1], d.tile[2] * d.grid[1], THREE.RGBAFormat, THREE.UnsignedByteType),
      pmi: volumeTexture(new Uint8Array(pmi), p.tile[0] * p.grid[0], p.tile[1], p.tile[2] * p.grid[1], THREE.RedFormat, THREE.UnsignedByteType),
      annotations,
    };
    this.cache.set(info.name, data);
    return data;
  }

  async select(name) {
    const info = this.datasets.find((d) => d.name === name);
    for (const button of this.root.querySelectorAll(".dataset-tabs button")) button.classList.toggle("active", button.dataset.name === name);
    this.root.classList.remove("loaded");
    const data = await this.load(info);
    this.info = info;
    this.content.clear();
    this.organs = [];
    this.targets = [];
    this.landmarks = null;

    const [X, Y, Z] = info.shape_xyz;
    const axes = voxelToWorld(info.voxel_to_ras);
    const size = axes.map((a, i) => a.clone().multiplyScalar(info.shape_xyz[i]));
    this.boxMatrix = new THREE.Matrix4().makeBasis(size[0], size[1], size[2]);
    // voxel index (x, y, z) to world mm, centred on the volume.
    this.voxelMatrix = new THREE.Matrix4().makeBasis(axes[0], axes[1], axes[2]);
    const centre = new THREE.Vector3((X - 1) / 2, (Y - 1) / 2, (Z - 1) / 2).applyMatrix4(this.voxelMatrix);
    this.voxelMatrix.setPosition(centre.negate());

    const d = info.displacement;
    const p = info.pmi;
    this.planes = {};
    for (const [plane, [a, b, c, axis]] of Object.entries(ORIENTATIONS)) {
      const material = new THREE.ShaderMaterial({
        glslVersion: THREE.GLSL3,
        vertexShader: SLICE_VERTEX,
        fragmentShader: SLICE_FRAGMENT,
        side: THREE.DoubleSide,
        transparent: true,
        uniforms: {
          uPlaneToObject: { value: new THREE.Matrix4() },
          uFixed: { value: data.fixed }, uMoving: { value: data.moving },
          uDisplacement: { value: data.displacement }, uPmi: { value: data.pmi }, uLut: { value: this.lut },
          uDims: { value: new THREE.Vector3(X, Y, Z) },
          uDispTile: { value: new THREE.Vector3(...d.tile) }, uDispGrid: { value: new THREE.Vector2(...d.grid) },
          uDispDecode: { value: new THREE.Vector2(d.offset, d.scale) },
          uPmiTile: { value: new THREE.Vector3(...p.tile) }, uPmiGrid: { value: new THREE.Vector2(...p.grid) },
          uPmiLattice: { value: new THREE.Vector2(p.lattice_offset, p.lattice_stride) },
          uRange: { value: new THREE.Vector2(...info.pmi_range) },
          uFrame0: { value: 0 }, uFrame1: { value: 0 }, uMix: { value: 0 }, uMode: { value: this.mode }, uChecker: { value: 8 },
        },
      });
      const mesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), material);
      mesh.matrixAutoUpdate = false;
      this.content.add(mesh);
      const basis = new THREE.Matrix4().makeBasis(new THREE.Vector3(...a), new THREE.Vector3(...b), new THREE.Vector3(...c));
      this.planes[plane] = { mesh, material, basis, axis, position: info.default_slices[plane] };
    }
    this.updatePlanes();
    if (info.annotations.organs) this.loadOrgans(data.annotations);
    else this.loadLandmarks(data.annotations);

    // frame the whole volume for organs; for landmarks, frame the landmark cloud and its surroundings.
    let target = new THREE.Vector3();
    let radius = 0.82 * 0.5 * size.reduce((sum, v) => sum.add(v.clone().set(Math.abs(v.x), Math.abs(v.y), Math.abs(v.z))), new THREE.Vector3()).length();
    if (this.landmarks) {
      const points = [];
      for (let i = 0; i < this.landmarks.n; i++) {
        points.push(new THREE.Vector3(...this.landmarks.fixed.slice(3 * i, 3 * i + 3)).applyMatrix4(this.voxelMatrix));
      }
      target = points.reduce((sum, v) => sum.add(v), new THREE.Vector3()).multiplyScalar(1 / points.length);
      radius = Math.max(...points.map((v) => v.distanceTo(target))) + 60;
    }
    const distance = radius / Math.sin(THREE.MathUtils.degToRad(this.camera.fov / 2));
    this.camera.position.copy(new THREE.Vector3(-0.55, 0.6, 1).normalize().multiplyScalar(distance).add(target));
    this.controls.target.copy(target);
    this.controls.autoRotate = true;
    this.syncDataset();
    this.time = 0;
    this.holdUntil = undefined;
    this.playing = true;
    this.syncPlay();
    this.root.classList.add("loaded");
  }

  loadOrgans(buffer) {
    const info = this.info;
    const frames = info.frames.length;
    const scale = info.annotations.position_scale;
    for (const organ of info.annotations.organs) {
      const faces = new Uint32Array(buffer, organ.faces_offset, organ.n_faces * 3);
      const positions = new Int16Array(buffer, organ.positions_offset, frames * organ.n_vertices * 3);
      const geometry = new THREE.BufferGeometry();
      const current = new Float32Array(organ.n_vertices * 3);
      geometry.setAttribute("position", new THREE.BufferAttribute(current, 3));
      geometry.setIndex(new THREE.BufferAttribute(faces, 1));
      const material = new THREE.MeshStandardMaterial({ color: ORGAN_COLORS[organ.label], roughness: 0.45, metalness: 0.05, transparent: true, opacity: 0.92 });
      const mesh = new THREE.Mesh(geometry, material);
      mesh.matrixAutoUpdate = false;
      mesh.matrix.copy(this.voxelMatrix);
      mesh.renderOrder = 2;
      this.content.add(mesh);
      this.organs.push({ mesh, positions, current, n: organ.n_vertices, scale });

      const targetFaces = new Uint32Array(buffer, organ.target_faces_offset, organ.n_target_faces * 3);
      const targetVertices = new Int16Array(buffer, organ.target_vertices_offset, organ.n_target_vertices * 3);
      const targetGeometry = new THREE.BufferGeometry();
      targetGeometry.setAttribute("position", new THREE.BufferAttribute(Float32Array.from(targetVertices, (v) => v / scale), 3));
      targetGeometry.setIndex(new THREE.BufferAttribute(targetFaces, 1));
      targetGeometry.computeVertexNormals();
      const ghost = new THREE.MeshStandardMaterial({ color: ORGAN_COLORS[organ.label], roughness: 0.6, transparent: true, opacity: 0.2, depthWrite: false, side: THREE.DoubleSide });
      const target = new THREE.Mesh(targetGeometry, ghost);
      target.matrixAutoUpdate = false;
      target.matrix.copy(this.voxelMatrix);
      target.renderOrder = 3;
      this.content.add(target);
      this.targets.push(target);
    }
  }

  // landmarks are drawn on top of the slices so the error lines stay readable from any angle.
  loadLandmarks(buffer) {
    const spec = this.info.annotations.landmarks;
    const frames = this.info.frames.length;
    const fixed = new Float32Array(buffer, spec.fixed_offset, spec.n * 3);
    const positions = new Float32Array(buffer, spec.positions_offset, frames * spec.n * 3);
    const errors = new Float32Array(buffer, spec.errors_offset, frames * spec.n);
    const sphere = new THREE.SphereGeometry(1.5, 16, 12);
    const overlay = (color) => new THREE.MeshBasicMaterial({ color, depthTest: false, transparent: true });
    const fixedMesh = new THREE.InstancedMesh(sphere, overlay(0xffffff), spec.n);
    const movingMesh = new THREE.InstancedMesh(sphere, overlay(0xf59e0b), spec.n);
    const matrix = new THREE.Matrix4();
    const point = new THREE.Vector3();
    for (let i = 0; i < spec.n; i++) {
      point.set(fixed[3 * i], fixed[3 * i + 1], fixed[3 * i + 2]).applyMatrix4(this.voxelMatrix);
      fixedMesh.setMatrixAt(i, matrix.makeTranslation(point.x, point.y, point.z));
    }
    const lineGeometry = new THREE.BufferGeometry();
    const linePositions = new Float32Array(spec.n * 6);
    const lineColors = new Float32Array(spec.n * 6);
    lineGeometry.setAttribute("position", new THREE.BufferAttribute(linePositions, 3));
    lineGeometry.setAttribute("color", new THREE.BufferAttribute(lineColors, 3));
    const lines = new THREE.LineSegments(lineGeometry, new THREE.LineBasicMaterial({ vertexColors: true, depthTest: false, transparent: true }));
    for (const [object, order] of [[lines, 10], [fixedMesh, 11], [movingMesh, 12]]) {
      object.renderOrder = order;
      object.frustumCulled = false;
      this.content.add(object);
    }
    this.landmarks = { n: spec.n, fixed, positions, errors, fixedMesh, movingMesh, lines, linePositions, lineColors };
  }

  updatePlanes() {
    const dims = this.info.shape_xyz;
    for (const plane of Object.values(this.planes)) {
      const local = plane.basis.clone();
      const translation = [0, 0, 0];
      translation[plane.axis] = (plane.position + 0.5) / dims[plane.axis] - 0.5;
      local.setPosition(...translation);
      plane.material.uniforms.uPlaneToObject.value.copy(local);
      plane.mesh.matrix.multiplyMatrices(this.boxMatrix, local);
      plane.mesh.matrixWorldNeedsUpdate = true;
    }
  }

  bindControls() {
    const tabs = this.root.querySelector(".dataset-tabs");
    for (const info of this.datasets) {
      const button = document.createElement("button");
      button.textContent = info.title;
      button.dataset.name = info.name;
      button.addEventListener("click", () => this.select(info.name));
      tabs.appendChild(button);
    }
    this.scrub = this.root.querySelector("input.scrub");
    this.scrub.addEventListener("input", () => {
      this.time = parseFloat(this.scrub.value);
      this.playing = false;
      this.syncPlay();
    });
    this.playButton = this.root.querySelector("button.play");
    this.playButton.addEventListener("click", () => {
      if (!this.playing && this.time >= this.info.frames.length - 1) this.time = 0;
      this.playing = !this.playing;
      this.syncPlay();
    });
    for (const button of this.root.querySelectorAll(".mode-buttons button")) {
      button.addEventListener("click", () => {
        this.mode = parseInt(button.dataset.mode, 10);
        for (const b of this.root.querySelectorAll(".mode-buttons button")) b.classList.toggle("active", b === button);
        for (const plane of Object.values(this.planes)) plane.material.uniforms.uMode.value = this.mode;
      });
    }
    this.root.querySelector("input.annotations").addEventListener("change", (e) => this.setAnnotationVisibility("moving", e.target.checked));
    this.root.querySelector("input.targets").addEventListener("change", (e) => this.setAnnotationVisibility("fixed", e.target.checked));
    for (const slider of this.root.querySelectorAll("input.plane")) {
      slider.addEventListener("input", () => {
        this.planes[slider.dataset.plane].position = parseInt(slider.value, 10);
        this.updatePlanes();
      });
    }
  }

  setAnnotationVisibility(which, visible) {
    if (which === "moving") {
      this.organs.forEach((o) => (o.mesh.visible = visible));
      if (this.landmarks) this.landmarks.movingMesh.visible = this.landmarks.lines.visible = visible;
    } else {
      this.targets.forEach((t) => (t.visible = visible));
      if (this.landmarks) this.landmarks.fixedMesh.visible = visible;
    }
  }

  // labels, legend, charts and sliders that depend on the selected dataset.
  syncDataset() {
    const info = this.info;
    const metric = info.metric;
    this.scrub.max = info.frames.length - 1;
    this.root.querySelector(".metric-label").textContent = metric.name;
    this.root.querySelector(".metric-caption").textContent = `${metric.name === "Dice" ? "Organ Dice" : "Landmark TRE"} (${metric.unit})`;
    this.root.querySelector(".mode-buttons [data-mode='1']").textContent = `Warped ${info.moving_name}`;
    this.root.querySelector(".mode-buttons [data-mode='0']").textContent = info.fixed_name;
    const organs = Boolean(info.annotations.organs);
    this.root.querySelector(".annotations-label").textContent = organs ? `${info.moving_name} organs (moving)` : `${info.moving_name} landmarks (moving)`;
    this.root.querySelector(".targets-label").textContent = organs ? `${info.fixed_name} organs (fixed)` : `${info.fixed_name} landmarks (fixed)`;
    this.root.querySelector(".legend").innerHTML = organs
      ? `<span><i style="background:#e8a33d"></i>Liver</span><span><i style="background:#8f7cf0"></i>Spleen</span><span><i style="background:#4cc9f0"></i>Kidneys</span>`
      : `<span><i style="background:#ffffff"></i>${info.fixed_name} landmarks</span><span><i style="background:#f59e0b"></i>${info.moving_name} landmarks</span><span><i class="swatch-error"></i>Landmark error (0&ndash;10 mm)</span>`;
    for (const input of this.root.querySelectorAll("input.annotations, input.targets")) input.checked = true;
    for (const slider of this.root.querySelectorAll("input.plane")) {
      const plane = this.planes[slider.dataset.plane];
      slider.max = info.shape_xyz[plane.axis] - 1;
      slider.value = plane.position;
    }
    sparkline(this.root.querySelector("svg.metric-chart"), info.frames.map((f) => f.metric), "#1f4e8c");
    sparkline(this.root.querySelector("svg.pmi-chart"), info.frames.map((f) => f.pmi_mean), "#1a9850");
    this.root.querySelector(".viewer-note").textContent = `${info.sample_id} · final ${metric.name} ${info.final_metric.toFixed(metric.unit === "%" ? 1 : 2)}${metric.unit === "%" ? "%" : " mm"}`;
  }

  syncPlay() {
    this.playButton.textContent = this.playing ? "Pause" : "Play";
  }

  applyTime() {
    const frames = this.info.frames;
    const f0 = Math.min(Math.floor(this.time), frames.length - 1);
    const f1 = Math.min(f0 + 1, frames.length - 1);
    const mix = this.time - f0;
    for (const plane of Object.values(this.planes)) {
      plane.material.uniforms.uFrame0.value = f0;
      plane.material.uniforms.uFrame1.value = f1;
      plane.material.uniforms.uMix.value = mix;
    }
    for (const organ of this.organs) {
      const stride = organ.n * 3;
      const a = f0 * stride, b = f1 * stride;
      for (let i = 0; i < stride; i++) organ.current[i] = (organ.positions[a + i] * (1 - mix) + organ.positions[b + i] * mix) / organ.scale;
      organ.mesh.geometry.attributes.position.needsUpdate = true;
      organ.mesh.geometry.computeVertexNormals();
    }
    if (this.landmarks) this.applyLandmarks(f0, f1, mix);
    const value = frames[f0].metric * (1 - mix) + frames[f1].metric * mix;
    const metric = this.info.metric;
    this.root.querySelector(".metric-value").textContent = `${value.toFixed(metric.unit === "%" ? 1 : 2)}${metric.unit === "%" ? "%" : " mm"}`;
    const frame = frames[Math.round(this.time)];
    this.root.querySelector(".iteration-value").textContent = `${frame.iteration}`;
    this.root.querySelector(".stage-value").textContent = frame.stage_label;
    const fraction = this.time / (frames.length - 1);
    for (const cursor of this.root.querySelectorAll(".chart-cursor")) cursor.style.left = `${fraction * 100}%`;
    this.scrub.value = this.time;
  }

  applyLandmarks(f0, f1, mix) {
    const l = this.landmarks;
    const matrix = new THREE.Matrix4();
    const fixed = new THREE.Vector3();
    const moving = new THREE.Vector3();
    const color = new THREE.Color();
    for (let i = 0; i < l.n; i++) {
      const a = (f0 * l.n + i) * 3, b = (f1 * l.n + i) * 3;
      moving.set(
        l.positions[a] * (1 - mix) + l.positions[b] * mix,
        l.positions[a + 1] * (1 - mix) + l.positions[b + 1] * mix,
        l.positions[a + 2] * (1 - mix) + l.positions[b + 2] * mix,
      ).applyMatrix4(this.voxelMatrix);
      fixed.set(l.fixed[3 * i], l.fixed[3 * i + 1], l.fixed[3 * i + 2]).applyMatrix4(this.voxelMatrix);
      l.movingMesh.setMatrixAt(i, matrix.makeTranslation(moving.x, moving.y, moving.z));
      l.linePositions.set([fixed.x, fixed.y, fixed.z, moving.x, moving.y, moving.z], i * 6);
      errorColor(l.errors[f0 * l.n + i] * (1 - mix) + l.errors[f1 * l.n + i] * mix, color);
      l.lineColors.set([color.r, color.g, color.b, color.r, color.g, color.b], i * 6);
    }
    l.movingMesh.instanceMatrix.needsUpdate = true;
    l.lines.geometry.attributes.position.needsUpdate = true;
    l.lines.geometry.attributes.color.needsUpdate = true;
  }

  loop() {
    if (!this.visible) return;
    const now = performance.now();
    const elapsed = (now - this.lastTick) / 1000;
    this.lastTick = now;
    if (this.info) {
      const frames = this.info.frames.length;
      if (this.playing) {
        this.time += elapsed * this.info.frames_per_second;
        if (this.time >= frames - 1) {
          this.time = frames - 1;
          this.holdUntil = this.holdUntil ?? now + 2500;
          if (now > this.holdUntil) {
            this.time = 0;
            this.holdUntil = undefined;
          }
        }
      }
      this.applyTime();
    }
    this.controls.update();
    fitRenderer(this.renderer, this.camera, this.canvas);
    this.renderer.render(this.scene, this.camera);
    requestAnimationFrame(() => this.loop());
  }
}
