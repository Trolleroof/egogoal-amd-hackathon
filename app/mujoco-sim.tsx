"use client";

import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

export type Plan = {
  shot: string;
  times: number[];
  ctrl: number[][];
  stand: number[];
  pelvis_pos: [number, number, number];
  pelvis_quat: [number, number, number, number];
  ball_pos: [number, number, number];
  roll_time: number;
  scene: { goal_y: number; goalie_x: number };
};

type GeomDesc = {
  type: number;
  size: [number, number, number];
  rgba: [number, number, number, number];
  positions?: Float32Array;
  indices?: Uint32Array;
};

// mjtGeom ids.
const PLANE = 0;
const SPHERE = 2;
const CAPSULE = 3;
const ELLIPSOID = 4;
const CYLINDER = 5;
const BOX = 6;
const MESH = 7;

function geometryFor(desc: GeomDesc): THREE.BufferGeometry | null {
  const [sx, sy, sz] = desc.size;
  switch (desc.type) {
    case PLANE:
      return new THREE.PlaneGeometry(60, 60);
    case SPHERE:
      return new THREE.SphereGeometry(sx, 28, 18);
    case CAPSULE: {
      const g = new THREE.CapsuleGeometry(sx, 2 * sz, 8, 20);
      g.rotateX(Math.PI / 2);
      return g;
    }
    case ELLIPSOID: {
      const g = new THREE.SphereGeometry(1, 24, 16);
      g.scale(sx, sy, sz);
      return g;
    }
    case CYLINDER: {
      const g = new THREE.CylinderGeometry(sx, sx, 2 * sz, 24);
      g.rotateX(Math.PI / 2);
      return g;
    }
    case BOX:
      return new THREE.BoxGeometry(2 * sx, 2 * sy, 2 * sz);
    case MESH: {
      if (!desc.positions || !desc.indices) return null;
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(desc.positions, 3));
      g.setIndex(new THREE.BufferAttribute(desc.indices, 1));
      g.computeVertexNormals();
      return g;
    }
    default:
      return null;
  }
}

export default function MujocoSim({
  plan,
  goalieX,
  onGoalieX,
  goalieLimit,
}: {
  plan: Plan | null;
  goalieX: number;
  onGoalieX: (x: number) => void;
  goalieLimit: number;
}) {
  const mountRef = useRef<HTMLDivElement>(null);
  const workerRef = useRef<Worker | null>(null);
  const meshesRef = useRef<THREE.Object3D[]>([]);
  const [status, setStatus] = useState("Loading MuJoCo…");
  const [ready, setReady] = useState(false);
  const [clock, setClock] = useState(0);

  useEffect(() => {
    const mount = mountRef.current;
    if (!mount) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#0e1712");
    scene.fog = new THREE.Fog("#0e1712", 26, 60);

    const camera = new THREE.PerspectiveCamera(42, 1, 0.05, 300);
    // Frame the penalty spot (MuJoCo y≈8.6 → three z≈-8.6) with the goal
    // (y=10.5 → z=-10.5) behind it.
    camera.position.set(5.4, 2.4, -5.0);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.setPixelRatio(Math.min(2, window.devicePixelRatio));
    mount.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.target.set(0, 1.0, 6.0);
    controls.maxPolarAngle = Math.PI / 2 - 0.03;
    controls.minDistance = 2;
    controls.maxDistance = 40;
    controls.update();

    scene.add(new THREE.HemisphereLight(0xc8ddcc, 0x18291e, 1.35));
    const key = new THREE.DirectionalLight(0xffffff, 2.4);
    key.position.set(6, 13, -5);
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    key.shadow.camera.left = -14;
    key.shadow.camera.right = 14;
    key.shadow.camera.top = 18;
    key.shadow.camera.bottom = -8;
    key.shadow.bias = -0.0005;
    scene.add(key);

    // MuJoCo is z-up, three.js is y-up.
    const root = new THREE.Group();
    root.rotation.x = -Math.PI / 2;
    scene.add(root);

    const worker = new Worker("/mj-worker.js", { type: "module" });
    workerRef.current = worker;
    worker.onerror = (event) => {
      console.error("[mj] worker error", event);
      setStatus(`MuJoCo worker error: ${event.message ?? "crashed"}`);
    };

    const tmpMat = new THREE.Matrix4();
    const tmpQuat = new THREE.Quaternion();

    worker.onmessage = (event) => {
      const message = event.data;

      if (message.type === "status") {
        setStatus(message.text);
        return;
      }

      if (message.type === "error") {
        setStatus(`MuJoCo failed: ${message.text}`);
        return;
      }

      if (message.type === "ready") {
        const meshes: THREE.Object3D[] = [];
        for (const desc of message.geoms as GeomDesc[]) {
          const geometry = geometryFor(desc);
          if (!geometry) {
            meshes.push(new THREE.Object3D());
            continue;
          }
          const mesh = new THREE.Mesh(
            geometry,
            new THREE.MeshStandardMaterial({
              color: new THREE.Color(desc.rgba[0], desc.rgba[1], desc.rgba[2]),
              transparent: desc.rgba[3] < 1,
              opacity: desc.rgba[3],
              roughness: 0.68,
              metalness: 0.06,
            }),
          );
          mesh.castShadow = desc.type !== PLANE;
          mesh.receiveShadow = true;
          root.add(mesh);
          meshes.push(mesh);
        }
        meshesRef.current = meshes;
        setReady(true);
        setStatus("");
        return;
      }

      if (message.type === "frame") {
        const t = message.transforms as Float32Array;
        const meshes = meshesRef.current;
        for (let g = 0; g < meshes.length; g += 1) {
          const mesh = meshes[g];
          const o = g * 12;
          tmpMat.set(
            t[o + 3], t[o + 4], t[o + 5], 0,
            t[o + 6], t[o + 7], t[o + 8], 0,
            t[o + 9], t[o + 10], t[o + 11], 0,
            0, 0, 0, 1,
          );
          tmpQuat.setFromRotationMatrix(tmpMat);
          mesh.position.set(t[o], t[o + 1], t[o + 2]);
          mesh.quaternion.copy(tmpQuat);
        }
        setClock(message.time);
      }
    };

    worker.postMessage({ type: "init", goalieX });

    let raf = 0;
    const render = () => {
      raf = requestAnimationFrame(render);
      const width = mount.clientWidth;
      const height = mount.clientHeight;
      if (renderer.domElement.width !== width * renderer.getPixelRatio() || renderer.domElement.height !== height * renderer.getPixelRatio()) {
        renderer.setSize(width, height, false);
        camera.aspect = width / Math.max(1, height);
        camera.updateProjectionMatrix();
      }
      controls.update();
      renderer.render(scene, camera);
    };
    render();

    return () => {
      cancelAnimationFrame(raf);
      worker.terminate();
      controls.dispose();
      renderer.dispose();
      if (renderer.domElement.parentElement) renderer.domElement.parentElement.removeChild(renderer.domElement);
      workerRef.current = null;
    };
    // The scene is built once; keeper/plan updates are sent to the worker below.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Moving the keeper re-poses the live scene; a new plan starts a rollout.
  useEffect(() => {
    const worker = workerRef.current;
    if (!worker || !ready) return;
    if (plan) worker.postMessage({ type: "plan", plan, goalieX: plan.scene.goalie_x });
    else worker.postMessage({ type: "keeper", goalieX });
  }, [plan, goalieX, ready]);

  return (
    <div className="sim-view">
      <div ref={mountRef} className="sim-canvas" />
      {status ? <div className="sim-status">{status}</div> : null}
      <div className="sim-hint">DRAG TO ORBIT · SCROLL TO ZOOM · RIGHT-DRAG TO PAN</div>
      <div className="sim-controls">
        <button
          type="button"
          className="sim-play"
          disabled={!plan || !ready}
          onClick={() => workerRef.current?.postMessage({ type: "replay", goalieX: plan?.scene.goalie_x ?? goalieX })}
        >
          ▶ REPLAY
        </button>
        <input
          className="goalie-range"
          type="range"
          min={-goalieLimit}
          max={goalieLimit}
          step="0.01"
          value={goalieX}
          onChange={(event) => onGoalieX(Number(event.target.value))}
          aria-label="Keeper position"
        />
        <span className="sim-time">{clock.toFixed(2)}s</span>
      </div>
    </div>
  );
}
