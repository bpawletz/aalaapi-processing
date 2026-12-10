import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { SplatMesh } from "@sparkjsdev/spark";
import { WebSplatApi } from "./api";

interface CameraPose {
  id: number;
  img_name: string;
  position: [number, number, number];
  rotation?: number[][];
}

function applyThemeOverride(theme: string | null): void {
  if (theme === "dark" || theme === "light") {
    document.documentElement.style.colorScheme = theme;
  }
}

export async function mountViewer(root: HTMLElement, taskId: string): Promise<void> {
  const params = new URLSearchParams(window.location.search);
  const apiBase =
    params.get("api") ||
    import.meta.env.VITE_API_BASE_URL ||
    localStorage.getItem("splat_api_url") ||
    "http://localhost:8100";
  const apiKey =
    params.get("api_key") ||
    localStorage.getItem("splat_api_key") ||
    "change-me-local-dev-key";

  // Explicit iframe theme parameter for Safari compatibility
  applyThemeOverride(params.get("theme"));

  const api = new WebSplatApi(apiBase, apiKey);

  root.innerHTML = `
    <div class="viewer-root">
      <div class="viewer-status" id="viewer-status" role="status">Loading 3D Gaussian Splat...</div>
      <div class="viewer-hud">
        <div class="viewer-pill">
          <strong id="viewer-title">Aalaapi-Sky 3DGS Viewer</strong>
          <div id="viewer-meta" style="opacity: 0.78; margin-top: 2px;">Task ${taskId}</div>
        </div>
        <div class="viewer-pill row">
          <button class="btn" id="btn-reset" type="button">Reset View</button>
          <button class="btn" id="btn-fs" type="button">Fullscreen</button>
        </div>
      </div>
    </div>
  `;

  const container = root.querySelector(".viewer-root") as HTMLElement;
  const statusEl = root.querySelector("#viewer-status") as HTMLElement;
  const titleEl = root.querySelector("#viewer-title") as HTMLElement;
  const metaEl = root.querySelector("#viewer-meta") as HTMLElement;

  try {
    const task = await api.getTask(taskId);
    titleEl.textContent = task.name;
    metaEl.textContent = `${task.splat_count?.toLocaleString() ?? "?"} Gaussians · ${task.preset} · ${task.vram_profile}`;

    // Prefer full-SH .ply when compact (<25MB), otherwise universal .splat -> .spz
    const plyAsset = task.assets.find((a) => a.kind === "ply");
    const asset =
      (plyAsset && plyAsset.size_bytes < 25 * 1024 * 1024 ? plyAsset : null) ||
      task.assets.find((a) => a.kind === "splat") ||
      plyAsset ||
      task.assets.find((a) => a.kind === "spz");

    if (!asset) {
      throw new Error(`No splat asset available yet (task status: ${task.status}).`);
    }

    const splatUrl = api.assetUrl(task.id, asset.filename);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0a0d12);

    const camera = new THREE.PerspectiveCamera(
      60,
      window.innerWidth / window.innerHeight,
      0.05,
      1000
    );
    camera.position.set(0, 2.5, 6);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.domElement.className = "viewer-canvas";
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.target.set(0, 0, 0);

    const splat = new SplatMesh({ url: splatUrl });
    // Convert COLMAP/3DGS Y-down to Three.js Y-up
    splat.quaternion.set(1, 0, 0, 0);
    scene.add(splat);

    // Optional: position initial camera using drone poses from cameras.json (avoids far floater zoom-out)
    const camerasAsset = task.assets.find((a) => a.kind === "cameras");
    let defaultCamPos = new THREE.Vector3(0, 2.5, 6);
    let defaultTarget = new THREE.Vector3(0, 0, 0);
    let hasCameraRig = false;
    if (camerasAsset) {
      try {
        const camRes = await fetch(api.assetUrl(task.id, camerasAsset.filename));
        if (camRes.ok) {
          const poses = (await camRes.json()) as CameraPose[];
          if (poses.length > 0) {
            const pts = poses.map((pose) => new THREE.Vector3(pose.position[0], -pose.position[1], -pose.position[2]));
            const midIdx = Math.floor(pts.length / 2);
            const midPose = poses[midIdx];
            const mid = pts[midIdx];
            defaultCamPos = mid.clone();

            const avg = pts.reduce((acc, v) => acc.add(v), new THREE.Vector3()).divideScalar(pts.length);
            const spread = Math.max(pts.reduce((m, v) => Math.max(m, v.distanceTo(avg)), 1.0), 1.5);

            // Use the middle drone photo's actual forward look direction (+Z column of R_c2w)
            // converted from COLMAP Y-down to Three.js Y-up: (x, -y, -z)
            if (Array.isArray(midPose.rotation) && midPose.rotation.length === 3) {
              const r = midPose.rotation;
              const fwd = new THREE.Vector3(r[0][2], -r[1][2], -r[2][2]).normalize();
              defaultTarget = defaultCamPos.clone().addScaledVector(fwd, spread * 1.4);
            } else {
              defaultTarget = avg.clone().lerp(new THREE.Vector3(0, 0, 0), 0.65);
            }

            camera.position.copy(defaultCamPos);
            controls.target.copy(defaultTarget);
            controls.update();
            hasCameraRig = true;
          }
        }
      } catch {
        // Keep default camera position
      }
    }

    const resetView = () => {
      camera.position.copy(defaultCamPos);
      controls.target.copy(defaultTarget);
      controls.update();
    };

    root.querySelector("#btn-reset")?.addEventListener("click", resetView);
    root.querySelector("#btn-fs")?.addEventListener("click", () => {
      if (!document.fullscreenElement) {
        container.requestFullscreen?.();
      } else {
        document.exitFullscreen?.();
      }
    });

    window.addEventListener("resize", () => {
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    });

    // postMessage bridge for Aalaapi-Sky parent iframe integration
    window.addEventListener("message", (event) => {
      const msg = event.data as { type?: string; theme?: string } | null;
      if (!msg || typeof msg !== "object") return;
      if (msg.type === "viewer:reset") resetView();
      if (msg.type === "viewer:theme") applyThemeOverride(msg.theme ?? null);
    });

    await splat.initialized;
    statusEl.hidden = true;
    statusEl.style.display = "none";
    window.parent?.postMessage({ type: "viewer:ready", taskId: task.id }, "*");

    // Only fall back to bounding-box framing if cameras.json wasn't available
    if (!hasCameraRig) {
      try {
        const box = splat.getBoundingBox?.();
        if (box && !box.isEmpty()) {
          const center = box.getCenter(new THREE.Vector3());
          const size = Math.min(box.getSize(new THREE.Vector3()).length(), 30.0);
          const dist = Math.max(size * 0.45, 2.0);
          defaultTarget = center.clone();
          defaultCamPos = center.clone().add(new THREE.Vector3(0, dist * 0.35, dist));
          controls.target.copy(defaultTarget);
          camera.position.copy(defaultCamPos);
          controls.update();
        }
      } catch {
        // Keep default camera pose
      }
    }

    renderer.setAnimationLoop(() => {
      controls.update();
      renderer.render(scene, camera);
    });
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    statusEl.textContent = `Unable to load splat: ${message}`;
    window.parent?.postMessage({ type: "viewer:error", taskId, error: message }, "*");
  }
}
