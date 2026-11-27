import * as THREE from "three";

// matplotlib RdYlGn, the colour scale of the paper's local pmi figures.
const RDYLGN = ["#a50026", "#d73027", "#f46d43", "#fdae61", "#fee08b", "#ffffbf", "#d9ef8b", "#a6d96a", "#66bd63", "#1a9850", "#006837"];

function hexToRgb(hex) {
  const v = parseInt(hex.slice(1), 16);
  return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
}

// 256-entry lookup table, linearly interpolated between the matplotlib anchors.
export const PMI_LUT = (() => {
  const anchors = RDYLGN.map(hexToRgb);
  const lut = new Uint8Array(256 * 4);
  for (let i = 0; i < 256; i++) {
    const x = (i / 255) * (anchors.length - 1);
    const k = Math.min(Math.floor(x), anchors.length - 2);
    const f = x - k;
    for (let c = 0; c < 3; c++) lut[i * 4 + c] = Math.round(anchors[k][c] * (1 - f) + anchors[k + 1][c] * f);
    lut[i * 4 + 3] = 255;
  }
  return lut;
})();

export function lutTexture() {
  const texture = new THREE.DataTexture(PMI_LUT, 256, 1, THREE.RGBAFormat);
  texture.magFilter = THREE.LinearFilter;
  texture.minFilter = THREE.LinearFilter;
  texture.needsUpdate = true;
  return texture;
}

export function cssGradient() {
  return `linear-gradient(90deg, ${RDYLGN.join(", ")})`;
}

export async function loadBinary(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`failed to load ${url}: ${response.status}`);
  return response.arrayBuffer();
}

export function volumeTexture(data, width, height, depth, format, type) {
  const texture = new THREE.Data3DTexture(data, width, height, depth);
  texture.format = format;
  texture.type = type;
  texture.minFilter = THREE.LinearFilter;
  texture.magFilter = THREE.LinearFilter;
  texture.unpackAlignment = 1;
  texture.needsUpdate = true;
  return texture;
}

// renderer that only draws while its canvas is on screen.
export function makeRenderer(canvas) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setClearColor(0x000000, 0);
  return renderer;
}

export function observeVisibility(element, onChange) {
  const observer = new IntersectionObserver((entries) => entries.forEach((e) => onChange(e.isIntersecting)), { threshold: 0.01 });
  observer.observe(element);
}

export function fitRenderer(renderer, camera, canvas) {
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  const size = renderer.getSize(new THREE.Vector2());
  if (size.x !== width || size.y !== height) {
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    // the scenes are framed for a landscape canvas; zoom out on portrait screens.
    camera.zoom = Math.min(1, camera.aspect / 1.4);
    camera.updateProjectionMatrix();
  }
}
