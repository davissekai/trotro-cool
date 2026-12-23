import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";

const canvas = document.getElementById("viewport");
const loadingEl = document.getElementById("loading");
const modelSelect = document.getElementById("modelSelect");

const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.1;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0f172a);

const camera = new THREE.PerspectiveCamera(42, 1, 0.05, 200);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.07;

// Studio lighting
scene.add(new THREE.HemisphereLight(0xe2e8f0, 0x334155, 1.1));
const key = new THREE.DirectionalLight(0xffffff, 1.6);
key.position.set(8, 12, 10);
scene.add(key);
const fill = new THREE.DirectionalLight(0x93c5fd, 0.7);
fill.position.set(-8, 6, -6);
scene.add(fill);

const grid = new THREE.GridHelper(12, 24, 0x334155, 0x1e293b);
scene.add(grid);

const loader = new GLTFLoader();
let currentRoot = null;
let wireframe = false;
let defaultCamPos = new THREE.Vector3(6, 3.8, 6);
let defaultTarget = new THREE.Vector3(0, 1, 0);

function fitCameraToObject(obj) {
  const box = new THREE.Box3().setFromObject(obj);
  const size = box.getSize(new THREE.Vector3());
  const center = box.getCenter(new THREE.Vector3());
  // Put bottom of model on y = 0 grid
  obj.position.sub(new THREE.Vector3(center.x, box.min.y, center.z));

  const newBox = new THREE.Box3().setFromObject(obj);
  const newCenter = newBox.getCenter(new THREE.Vector3());
  const maxDim = Math.max(size.x, size.y, size.z, 0.5);
  const dist = maxDim * 1.65;
  defaultCamPos = new THREE.Vector3(newCenter.x + dist * 0.78, newCenter.y + dist * 0.48, newCenter.z + dist * 0.78);
  defaultTarget = newCenter.clone();
  camera.position.copy(defaultCamPos);
  controls.target.copy(defaultTarget);
  controls.update();
}

function loadModel(filename) {
  loadingEl.style.display = "block";
  loadingEl.textContent = `Loading ${filename}...`;
  if (currentRoot) {
    scene.remove(currentRoot);
    currentRoot = null;
  }
  loader.load(
    `./models/${filename}`,
    (gltf) => {
      const root = gltf.scene;
      // build123d export_gltf already exports 1:1 meters in glTF Y-up coordinates
      root.traverse((child) => {
        if (child.isMesh && child.material) {
          child.material.wireframe = wireframe;
        }
      });
      scene.add(root);
      currentRoot = root;
      fitCameraToObject(root);
      loadingEl.style.display = "none";
    },
    undefined,
    (err) => {
      loadingEl.textContent = `Failed to load ${filename}`;
      console.error(err);
    }
  );
}

modelSelect.addEventListener("change", () => loadModel(modelSelect.value));
document.getElementById("btnReset").addEventListener("click", () => {
  camera.position.copy(defaultCamPos);
  controls.target.copy(defaultTarget);
  controls.update();
});
document.getElementById("btnWire").addEventListener("click", (e) => {
  wireframe = !wireframe;
  e.target.classList.toggle("btn-active", wireframe);
  if (currentRoot) {
    currentRoot.traverse((c) => {
      if (c.isMesh && c.material) c.material.wireframe = wireframe;
    });
  }
});

// Plain-English Accra Strip-Down Simulator (calibrated to CoolProp sim/stripdown.py)
const chkSolar = document.getElementById("chkSolar");
const chkErv = document.getElementById("chkErv");
const chkDual = document.getElementById("chkDual");
const rngBatt = document.getElementById("rngBatt");
const rngAmb = document.getElementById("rngAmb");
const rngPax = document.getElementById("rngPax");

const presetBtns = ["presetV1", "presetNoSolar", "presetLite", "presetPassive"].map((id) =>
  document.getElementById(id)
);
let activeCooling = true;

function setActivePreset(id) {
  presetBtns.forEach((b) => b.classList.toggle("btn-active", b.id === id));
}

document.getElementById("presetV1").addEventListener("click", () => {
  activeCooling = true;
  chkSolar.checked = true;
  chkErv.checked = true;
  chkDual.checked = true;
  rngBatt.value = 5.4;
  setActivePreset("presetV1");
  updateSim();
});
document.getElementById("presetNoSolar").addEventListener("click", () => {
  activeCooling = true;
  chkSolar.checked = false;
  chkErv.checked = true;
  chkDual.checked = true;
  rngBatt.value = 5.4;
  setActivePreset("presetNoSolar");
  updateSim();
});
document.getElementById("presetLite").addEventListener("click", () => {
  activeCooling = true;
  chkSolar.checked = false;
  chkErv.checked = false;
  chkDual.checked = false;
  rngBatt.value = 2.5;
  setActivePreset("presetLite");
  updateSim();
});
document.getElementById("presetPassive").addEventListener("click", () => {
  activeCooling = false;
  chkSolar.checked = false;
  chkErv.checked = false;
  chkDual.checked = false;
  rngBatt.value = 1.5;
  setActivePreset("presetPassive");
  updateSim();
});

function updateSim() {
  const solar = chkSolar.checked;
  const erv = chkErv.checked;
  const dual = chkDual.checked;
  const batt = parseFloat(rngBatt.value);
  const amb = parseFloat(rngAmb.value);
  const pax = parseInt(rngPax.value, 10);

  document.getElementById("lblBatt").textContent = `${batt.toFixed(1)} kWh`;
  document.getElementById("lblAmb").textContent = `${amb.toFixed(1)} °C`;
  document.getElementById("lblPax").textContent = `${pax} people`;

  // Calibrated thermal model (matches sim/stripdown.py Case A1 23 pax = 6.22 kW w/ ERV, 7.67 kW w/o ERV)
  const metabolicKw = pax * 0.12;
  const envelopeKw = 2.07 * ((amb - 26.5) / 7.5 * 0.35 + 0.65);
  const ventKw = (erv ? 1.39 : 2.84) * (pax / 23.0) * Math.max(0.5, (amb - 24) / 10);
  const totalLoadKw = metabolicKw + envelopeKw + ventKw;

  const capKw = !activeCooling ? 0.0 : dual ? 7.0 : 4.2;
  let cabinTemp;
  if (!activeCooling) {
    cabinTemp = amb + 4.8 + pax * 0.08;
  } else if (capKw >= totalLoadKw) {
    cabinTemp = 25.5 + (totalLoadKw / capKw) * 1.1;
  } else {
    const deficit = totalLoadKw - capKw;
    cabinTemp = 26.5 + deficit * 4.7;
  }
  const jetDelta = activeCooling ? 3.85 : 3.1;
  const feelsLike = cabinTemp - jetDelta;

  const elecDrawKw = !activeCooling
    ? 0.25
    : Math.min(totalLoadKw, capKw) / 2.47 + 0.15 - (solar ? 0.65 : 0.0);
  const usableKwh = batt * 0.85;
  const runMin = Math.min(360, Math.round((usableKwh / Math.max(0.25, elecDrawKw)) * 60));

  // Ballpark kit cost (calibrated to sim/stripdown.py)
  let cost = 800; // safari roof + insulation + tint + ducts + fans
  if (activeCooling) cost += dual ? 2300 : 950;
  if (erv && activeCooling) cost += 480;
  if (solar) cost += 740;
  if (activeCooling) cost += Math.round(batt * 310);

  const kpiFeels = document.getElementById("kpiFeels");
  kpiFeels.textContent = `${feelsLike.toFixed(1)} °C`;
  kpiFeels.style.color = feelsLike <= 25 ? "#22c55e" : feelsLike <= 29 ? "#f59e0b" : "#ef4444";
  document.getElementById("kpiTemp").textContent = `${cabinTemp.toFixed(1)} °C`;
  document.getElementById("kpiRun").textContent = activeCooling ? `${runMin} min` : "Fans only";
  document.getElementById("kpiCost").textContent = `~$${cost.toLocaleString()}`;
}

[chkSolar, chkErv, chkDual, rngBatt, rngAmb, rngPax].forEach((el) =>
  el.addEventListener("input", () => {
    activeCooling = true;
    updateSim();
  })
);

function resize() {
  const w = canvas.parentElement.clientWidth;
  const h = canvas.parentElement.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / Math.max(1, h);
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", resize);
resize();
loadModel("sprinter_vehicle_assembly.glb");
updateSim();

(function animate() {
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);
})();
