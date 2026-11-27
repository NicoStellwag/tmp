import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { PMI_LUT, lutTexture, loadBinary, volumeTexture, makeRenderer, observeVisibility, fitRenderer } from "./common.js";

const VERTEX = /* glsl */ `
out vec3 vObject;
void main() {
  vObject = position;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`;

// front-to-back ray marching through the post-resection mri, highlighting low local pmi.
const FRAGMENT = /* glsl */ `
precision highp float;
precision highp sampler3D;
uniform sampler3D uVolume;
uniform sampler3D uMask;
uniform sampler2D uLut;
uniform vec3 uCamera;
uniform vec3 uTexel;
uniform vec2 uRange;
uniform float uThreshold;
uniform float uTumor;
uniform float uContext;
uniform float uSteps;
in vec3 vObject;
out vec4 outColor;

vec2 hitBox(vec3 origin, vec3 direction) {
  vec3 inverse = 1.0 / direction;
  vec3 t0 = (vec3(-0.5) - origin) * inverse;
  vec3 t1 = (vec3(0.5) - origin) * inverse;
  vec3 near = min(t0, t1);
  vec3 far = max(t0, t1);
  return vec2(max(max(near.x, near.y), near.z), min(min(far.x, far.y), far.z));
}

float pmiAt(vec3 p) {
  return mix(uRange.x, uRange.y, (texture(uVolume, p).b * 255.0 - 1.0) / 254.0);
}

void main() {
  vec3 direction = normalize(vObject - uCamera);
  vec2 bounds = hitBox(uCamera, direction);
  bounds.x = max(bounds.x, 0.0);
  if (bounds.x >= bounds.y) discard;
  float dt = 1.0 / uSteps;
  float jitter = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
  vec4 accumulated = vec4(0.0);
  for (float s = bounds.x + dt * jitter; s < bounds.y; s += dt) {
    vec3 p = uCamera + direction * s + 0.5;
    // mask is nonzero inside the brain roi.
    float edge = texture(uMask, p).r * 255.0 / 32.0;
    if (edge < 0.5) continue;
    vec4 voxel = texture(uVolume, p);
    float pmi = mix(uRange.x, uRange.y, (voxel.b * 255.0 - 1.0) / 254.0);
    float g = voxel.g;
    vec4 color = vec4(vec3(0.78, 0.82, 0.9) * g, uContext * g * g);
    if (pmi < uThreshold) {
      vec3 gradient = vec3(
        pmiAt(p + vec3(uTexel.x, 0.0, 0.0)) - pmiAt(p - vec3(uTexel.x, 0.0, 0.0)),
        pmiAt(p + vec3(0.0, uTexel.y, 0.0)) - pmiAt(p - vec3(0.0, uTexel.y, 0.0)),
        pmiAt(p + vec3(0.0, 0.0, uTexel.z)) - pmiAt(p - vec3(0.0, 0.0, uTexel.z)));
      float shade = 0.45 + 0.55 * abs(dot(normalize(gradient + 1e-6), direction));
      float depth = clamp((uThreshold - pmi) / 2.0, 0.0, 1.0);
      vec3 lut = texture(uLut, vec2((pmi - uRange.x) / (uRange.y - uRange.x), 0.5)).rgb;
      color = vec4(lut * shade, mix(0.35, 0.95, depth));
    }
    if (uTumor > 0.5 && voxel.a > 0.5) {
      color.rgb = mix(color.rgb, vec3(0.66, 0.5, 0.95), 0.65);
      color.a = max(color.a, 0.22);
    }
    color.a = 1.0 - pow(1.0 - color.a, dt * 160.0);
    accumulated.rgb += (1.0 - accumulated.a) * color.a * color.rgb;
    accumulated.a += (1.0 - accumulated.a) * color.a;
    if (accumulated.a > 0.97) break;
  }
  if (accumulated.a < 0.004) discard;
  outColor = vec4(accumulated.rgb / accumulated.a, accumulated.a);
}`;

// voxel axis (x, y, z) to three.js world (L, S, A), mm.
function voxelToWorld(voxelToRas) {
  const column = (i) => {
    const r = voxelToRas[0][i], a = voxelToRas[1][i], s = voxelToRas[2][i];
    return new THREE.Vector3(-r, s, a);
  };
  return [column(0), column(1), column(2)];
}

function boxMatrix(axes, shapeXYZ) {
  const [ax, ay, az] = axes.map((axis, i) => axis.clone().multiplyScalar(shapeXYZ[i]));
  return new THREE.Matrix4().makeBasis(ax, ay, az);
}

class SliceView {
  constructor(canvas) {
    this.canvas = canvas;
    this.context = canvas.getContext("2d");
  }

  // upsample a 2d slice bilinearly so contours and colours stay smooth.
  draw(width, height, sample, scale) {
    const w = width * scale, h = height * scale;
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    const image = this.context.createImageData(w, h);
    for (let j = 0; j < h; j++) {
      for (let i = 0; i < w; i++) {
        const rgba = sample((i + 0.5) / scale - 0.5, (j + 0.5) / scale - 0.5);
        const o = (j * w + i) * 4;
        image.data[o] = rgba[0];
        image.data[o + 1] = rgba[1];
        image.data[o + 2] = rgba[2];
        image.data[o + 3] = rgba[3];
      }
    }
    this.context.putImageData(image, 0, 0);
  }
}

export class RemindViewer {
  constructor(root, manifest, dataUrl) {
    this.root = root;
    this.cases = manifest.remind;
    this.range = manifest.pmi_range;
    this.dataUrl = dataUrl;
    this.cache = new Map();
    this.threshold = 0.5;
    this.showTumor = true;
    this.plane = "coronal";
    this.visible = false;

    this.canvas = root.querySelector("canvas.volume");
    this.renderer = makeRenderer(this.canvas);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(32, 1, 1, 5000);
    this.camera.position.set(-140, 80, 240);
    this.controls = new OrbitControls(this.camera, this.canvas);
    this.controls.enableDamping = true;
    this.controls.autoRotate = true;
    this.controls.autoRotateSpeed = 0.8;
    this.controls.enableZoom = true;
    this.canvas.addEventListener("pointerdown", () => (this.controls.autoRotate = false));

    this.material = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: VERTEX,
      fragmentShader: FRAGMENT,
      side: THREE.BackSide,
      transparent: true,
      depthWrite: false,
      uniforms: {
        uVolume: { value: null }, uMask: { value: null }, uLut: { value: lutTexture() },
        uCamera: { value: new THREE.Vector3() }, uTexel: { value: new THREE.Vector3() },
        uRange: { value: new THREE.Vector2(...this.range) }, uThreshold: { value: this.threshold },
        uTumor: { value: 1 }, uContext: { value: 0.05 }, uSteps: { value: 320 },
      },
    });
    this.box = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), this.material);
    this.box.matrixAutoUpdate = false;
    this.scene.add(this.box);
    this.sliceOutline = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.PlaneGeometry(1, 1)),
      new THREE.LineBasicMaterial({ color: 0x7dd3fc, transparent: true, opacity: 0.75 }),
    );
    this.sliceOutline.matrixAutoUpdate = false;
    this.scene.add(this.sliceOutline);
    this.boxOutline = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(1, 1, 1)),
      new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.08 }),
    );
    this.boxOutline.matrixAutoUpdate = false;
    this.scene.add(this.boxOutline);

    this.views = ["pre", "post", "pmi"].map((name) => new SliceView(root.querySelector(`canvas.slice-${name}`)));
    this.bindControls();
    observeVisibility(this.canvas, (visible) => {
      this.visible = visible;
      if (visible) this.loop();
    });
    this.select(this.cases[0].case);
  }

  bindControls() {
    const tabs = this.root.querySelector(".case-tabs");
    for (const info of this.cases) {
      const button = document.createElement("button");
      button.textContent = info.case.replace("Case", "Case ");
      button.dataset.case = info.case;
      button.addEventListener("click", () => this.select(info.case));
      tabs.appendChild(button);
    }
    const threshold = this.root.querySelector("input.threshold");
    const thresholdLabel = this.root.querySelector(".threshold-value");
    threshold.addEventListener("input", () => {
      this.threshold = parseFloat(threshold.value);
      thresholdLabel.textContent = `${this.threshold.toFixed(1)} nats`;
      this.material.uniforms.uThreshold.value = this.threshold;
    });
    thresholdLabel.textContent = `${this.threshold.toFixed(1)} nats`;
    this.root.querySelector("input.tumor").addEventListener("change", (e) => {
      this.showTumor = e.target.checked;
      this.material.uniforms.uTumor.value = this.showTumor ? 1 : 0;
      this.drawSlices();
    });
    this.root.querySelector("input.context").addEventListener("input", (e) => {
      this.material.uniforms.uContext.value = parseFloat(e.target.value);
    });
    for (const button of this.root.querySelectorAll(".plane-buttons button")) {
      button.addEventListener("click", () => {
        this.plane = button.dataset.plane;
        this.index = Math.floor(this.planeSize() / 2);
        this.syncSlider();
        this.drawSlices();
      });
    }
    this.slider = this.root.querySelector("input.slice");
    this.slider.addEventListener("input", () => {
      this.index = parseInt(this.slider.value, 10);
      this.drawSlices();
    });
  }

  async load(info) {
    if (!this.cache.has(info.case)) {
      const buffer = await loadBinary(`${this.dataUrl}/${info.file}`);
      const [z, y, x] = info.shape_zyx;
      const n = x * y * z;
      const voxels = new Uint8Array(buffer, 0, n * 4);
      const mask = new Uint8Array(buffer, n * 4, n);
      this.cache.set(info.case, {
        voxels, mask,
        volume: volumeTexture(voxels, x, y, z, THREE.RGBAFormat, THREE.UnsignedByteType),
        maskTexture: volumeTexture(mask, x, y, z, THREE.RedFormat, THREE.UnsignedByteType),
      });
    }
    return this.cache.get(info.case);
  }

  async select(caseId) {
    const info = this.cases.find((c) => c.case === caseId);
    for (const button of this.root.querySelectorAll(".case-tabs button")) button.classList.toggle("active", button.dataset.case === caseId);
    const data = await this.load(info);
    this.info = info;
    this.data = data;
    const [z, y, x] = info.shape_zyx;
    this.shape = { x, y, z };
    this.axes = voxelToWorld(info.voxel_to_ras);
    this.box.matrix.copy(boxMatrix(this.axes, [x, y, z]));
    this.box.matrixWorldNeedsUpdate = true;
    this.boxOutline.matrix.copy(this.box.matrix);
    this.boxOutline.matrixWorldNeedsUpdate = true;
    this.material.uniforms.uVolume.value = data.volume;
    this.material.uniforms.uMask.value = data.maskTexture;
    this.material.uniforms.uTexel.value.set(1 / x, 1 / y, 1 / z);
    this.plane = info.view.plane;
    this.index = info.view.index;
    this.syncSlider();
    this.drawSlices();
    const stats = this.root.querySelector(".case-stats");
    stats.innerHTML = `Mean local PMI: <b>${info.tumor_mean_pmi.toFixed(2)}</b> nats inside the pre-operative tumor, <b>${info.outside_mean_pmi.toFixed(2)}</b> nats elsewhere in the brain (${info.sequence}).`;
    this.render();
  }

  planeSize() {
    return { axial: this.shape.z, coronal: this.shape.y, sagittal: this.shape.x }[this.plane];
  }

  syncSlider() {
    this.slider.max = this.planeSize() - 1;
    this.slider.value = this.index;
    for (const button of this.root.querySelectorAll(".plane-buttons button")) button.classList.toggle("active", button.dataset.plane === this.plane);
    this.updateOutline();
  }

  // outline of the displayed 2d slice inside the 3d view.
  updateOutline() {
    const { x, y, z } = this.shape;
    const f = (this.index + 0.5) / { axial: z, coronal: y, sagittal: x }[this.plane] - 0.5;
    const orient = {
      axial: new THREE.Matrix4().makeBasis(new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, 1)).setPosition(0, 0, f),
      coronal: new THREE.Matrix4().makeBasis(new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 0, 1), new THREE.Vector3(0, -1, 0)).setPosition(0, f, 0),
      sagittal: new THREE.Matrix4().makeBasis(new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, 1), new THREE.Vector3(1, 0, 0)).setPosition(f, 0, 0),
    }[this.plane];
    this.sliceOutline.matrix.multiplyMatrices(this.box.matrix, orient);
    this.sliceOutline.matrixWorldNeedsUpdate = true;
  }

  // radiological display: patient right on image left, superior / anterior up.
  sliceGeometry() {
    const { x, y, z } = this.shape;
    const k = this.index;
    if (this.plane === "axial") return { w: x, h: y, at: (i, j) => [i, j, k] };
    if (this.plane === "coronal") return { w: x, h: z, at: (i, j) => [i, k, z - 1 - j] };
    return { w: y, h: z, at: (i, j) => [k, i, z - 1 - j] };
  }

  drawSlices() {
    if (!this.data) return;
    this.updateOutline();
    const { voxels, mask } = this.data;
    const { x, y } = this.shape;
    const { w, h, at } = this.sliceGeometry();
    const read = (channel, i, j) => {
      const [vx, vy, vz] = at(i, j);
      const index = (vz * y + vy) * x + vx;
      return channel === 4 ? mask[index] : voxels[index * 4 + channel];
    };
    const bilinear = (channel, u, v) => {
      const i0 = Math.max(0, Math.min(w - 1, Math.floor(u))), j0 = Math.max(0, Math.min(h - 1, Math.floor(v)));
      const i1 = Math.min(w - 1, i0 + 1), j1 = Math.min(h - 1, j0 + 1);
      const fu = Math.max(0, Math.min(1, u - i0)), fv = Math.max(0, Math.min(1, v - j0));
      return (read(channel, i0, j0) * (1 - fu) + read(channel, i1, j0) * fu) * (1 - fv) + (read(channel, i0, j1) * (1 - fu) + read(channel, i1, j1) * fu) * fv;
    };
    const scale = 4;
    const tumorEdge = (u, v) => {
      if (!this.showTumor) return false;
      const d = 0.6 / scale * 2;
      const c = bilinear(3, u, v) > 127;
      return c && (bilinear(3, u + d, v) <= 127 || bilinear(3, u - d, v) <= 127 || bilinear(3, u, v + d) <= 127 || bilinear(3, u, v - d) <= 127);
    };
    const purple = [178, 132, 255, 255];
    const background = [0, 0, 0, 0];
    for (const [view, channel] of [[this.views[0], 0], [this.views[1], 1]]) {
      view.draw(w, h, (u, v) => {
        if (tumorEdge(u, v)) return purple;
        const g = bilinear(channel, u, v);
        return [g, g, g, 255];
      }, scale);
    }
    this.views[2].draw(w, h, (u, v) => {
      if (bilinear(4, u, v) < 16) return background;
      if (tumorEdge(u, v)) return purple;
      const q = Math.round(bilinear(2, u, v));
      return [PMI_LUT[q * 4], PMI_LUT[q * 4 + 1], PMI_LUT[q * 4 + 2], 255];
    }, scale);
    const physical = { axial: [x, y], coronal: [x, this.shape.z], sagittal: [y, this.shape.z] }[this.plane];
    for (const view of this.views) view.canvas.style.aspectRatio = `${physical[0]} / ${physical[1]}`;
    this.root.querySelector(".slice-index").textContent = `${this.plane} ${this.index + 1} / ${this.planeSize()}`;
  }

  render() {
    fitRenderer(this.renderer, this.camera, this.canvas);
    this.box.updateMatrixWorld();
    const inverse = this.box.matrixWorld.clone().invert();
    this.material.uniforms.uCamera.value.copy(this.camera.position).applyMatrix4(inverse);
    this.renderer.render(this.scene, this.camera);
  }

  loop() {
    if (!this.visible) return;
    this.controls.update();
    this.render();
    requestAnimationFrame(() => this.loop());
  }
}
