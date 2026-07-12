// Real MuJoCo, off the UI thread. Compiling the G1 model takes seconds of
// straight-line WASM work, and stepping runs continuously, so both live here
// and only geom transforms are shipped to the renderer.

let mj = null;
let model = null;
let data = null;
let plan = null;
let simTime = 0;
let playing = false;
let timestep = 0.002;
let ngeom = 0;
let ctrlBuffer = null;
let ballQpos = 0;
let ballDof = 0;
let goalieBody = 0;
let timer = null;

const post = (message, transfer) => self.postMessage(message, transfer ?? []);

function interpCtrl(times, ctrl, t, out) {
  const last = times.length - 1;
  if (t <= times[0]) {
    out.set(ctrl[0]);
    return;
  }
  if (t >= times[last]) {
    out.set(ctrl[last]);
    return;
  }
  let i = 1;
  while (i < last && times[i] < t) i += 1;
  const span = times[i] - times[i - 1] || 1e-9;
  const alpha = (t - times[i - 1]) / span;
  const a = ctrl[i - 1];
  const b = ctrl[i];
  for (let k = 0; k < a.length; k += 1) out[k] = a[k] + alpha * (b[k] - a[k]);
}

/** Serialize every geom's shape once, so the main thread can build meshes. */
function describeGeoms() {
  const type = model.geom_type;
  const size = model.geom_size;
  const rgba = model.geom_rgba;
  const dataId = model.geom_dataid;
  const meshVert = model.mesh_vert;
  const meshFace = model.mesh_face;
  const meshVertAdr = model.mesh_vertadr;
  const meshVertNum = model.mesh_vertnum;
  const meshFaceAdr = model.mesh_faceadr;
  const meshFaceNum = model.mesh_facenum;

  const geoms = [];
  const transfer = [];
  for (let g = 0; g < ngeom; g += 1) {
    const entry = {
      type: type[g],
      size: [size[g * 3], size[g * 3 + 1], size[g * 3 + 2]],
      rgba: [rgba[g * 4], rgba[g * 4 + 1], rgba[g * 4 + 2], rgba[g * 4 + 3]],
    };
    if (type[g] === 7) {
      const m = dataId[g];
      const vertAdr = meshVertAdr[m];
      const vertNum = meshVertNum[m];
      const faceAdr = meshFaceAdr[m];
      const faceNum = meshFaceNum[m];
      const positions = new Float32Array(vertNum * 3);
      for (let v = 0; v < vertNum * 3; v += 1) positions[v] = meshVert[vertAdr * 3 + v];
      const indices = new Uint32Array(faceNum * 3);
      for (let f = 0; f < faceNum * 3; f += 1) indices[f] = meshFace[faceAdr * 3 + f];
      entry.positions = positions;
      entry.indices = indices;
      transfer.push(positions.buffer, indices.buffer);
    }
    geoms.push(entry);
  }
  return { geoms, transfer };
}

function sendFrame() {
  const xpos = data.geom_xpos;
  const xmat = data.geom_xmat;
  const payload = new Float32Array(ngeom * 12);
  for (let g = 0; g < ngeom; g += 1) {
    payload[g * 12] = xpos[g * 3];
    payload[g * 12 + 1] = xpos[g * 3 + 1];
    payload[g * 12 + 2] = xpos[g * 3 + 2];
    for (let k = 0; k < 9; k += 1) payload[g * 12 + 3 + k] = xmat[g * 9 + k];
  }
  post({ type: "frame", transforms: payload, time: simTime, playing }, [payload.buffer]);
}

function resetSim(goalieX) {
  mj.mj_resetDataKeyframe(model, data, 0);
  model.body_pos[goalieBody * 3] = goalieX;
  const qpos = data.qpos;
  if (plan) {
    for (let i = 0; i < 3; i += 1) qpos[i] = plan.pelvis_pos[i];
    for (let i = 0; i < 4; i += 1) qpos[3 + i] = plan.pelvis_quat[i];
    for (let i = 0; i < 3; i += 1) qpos[ballQpos + i] = plan.ball_pos[i];
    qpos[ballQpos + 3] = 1;
    qpos[ballQpos + 4] = 0;
    qpos[ballQpos + 5] = 0;
    qpos[ballQpos + 6] = 0;
    const qvel = data.qvel;
    for (let i = 0; i < 6; i += 1) qvel[ballDof + i] = 0;
    data.ctrl.set(plan.stand);
  }
  simTime = 0;
  mj.mj_forward(model, data);
  sendFrame();
}

function tick() {
  if (!playing || !plan || !model) return;
  const duration = plan.times[plan.times.length - 1] + plan.roll_time;
  const stepsPerFrame = Math.max(1, Math.round(1 / 60 / timestep));
  const qpos = data.qpos;
  const qvel = data.qvel;
  for (let n = 0; n < stepsPerFrame && simTime < duration; n += 1) {
    const t = Math.min(simTime, plan.times[plan.times.length - 1]);
    interpCtrl(plan.times, plan.ctrl, t, ctrlBuffer);
    data.ctrl.set(ctrlBuffer);
    // The striker's root is kinematically pinned, exactly as the server-side
    // rollout does: only the limbs and the ball are dynamic.
    for (let i = 0; i < 3; i += 1) qpos[i] = plan.pelvis_pos[i];
    for (let i = 0; i < 4; i += 1) qpos[3 + i] = plan.pelvis_quat[i];
    for (let i = 0; i < 6; i += 1) qvel[i] = 0;
    mj.mj_step(model, data);
    simTime += timestep;
  }
  if (simTime >= duration) playing = false;
  sendFrame();
}

self.onmessage = async (event) => {
  const message = event.data;

  if (message.type === "init") {
    try {
      const glue = await import("/mujoco.js");
      mj = await glue.default({ locateFile: () => "/mujoco.wasm" });
      post({ type: "status", text: "Fetching scene…" });

      const manifest = await (await fetch("/mjcf/manifest.json")).json();
      const dirs = new Set();
      for (const file of manifest.files) {
        const parts = file.split("/");
        for (let i = 1; i <= parts.length - 1; i += 1) dirs.add("/work/" + parts.slice(0, i).join("/"));
      }
      try {
        mj.FS.mkdir("/work");
      } catch {}
      for (const dir of [...dirs].sort()) {
        try {
          mj.FS.mkdir(dir);
        } catch {}
      }
      await Promise.all(
        manifest.files.map(async (file) => {
          const bytes = new Uint8Array(await (await fetch(`/mjcf/${file}`)).arrayBuffer());
          mj.FS.writeFile(`/work/${file}`, bytes);
        }),
      );

      // The model compiler spawns pthreads and then blocks. Browser workers
      // can only boot while this thread is idle, so the pool must be fully
      // loaded before mj_loadXML is called or the compile deadlocks.
      // The compiler sizes its thread pool from hardwareConcurrency, so the
      // pre-warmed pool must cover it (plus headroom) or it deadlocks anyway.
      const poolSize = Math.min(20, (navigator.hardwareConcurrency || 4) + 2);
      while (mj.PThread.unusedWorkers.length < poolSize) mj.PThread.allocateUnusedWorker();
      await Promise.all(mj.PThread.unusedWorkers.map((w) => mj.PThread.loadWasmModuleToWorker(w)));

      post({ type: "status", text: "Compiling model…" });
      console.log("[mj] files written, calling mj_loadXML");
      const compileStart = performance.now();
      model = mj.MjModel.mj_loadXML(`/work/${manifest.scene}`);
      console.log("[mj] compiled in", Math.round(performance.now() - compileStart), "ms");
      data = new mj.MjData(model);
      ngeom = model.ngeom;
      timestep = model.opt.timestep || 0.002;
      ctrlBuffer = new Float64Array(model.nu);
      ballQpos = model.jnt_qposadr[model.jnt("ball_free").id];
      ballDof = model.jnt_dofadr[model.jnt("ball_free").id];
      goalieBody = model.body("goalie").id;

      const { geoms, transfer } = describeGeoms();
      post({ type: "ready", geoms }, transfer);

      resetSim(message.goalieX ?? 0);
      timer = setInterval(tick, 1000 / 60);
    } catch (error) {
      post({ type: "error", text: String(error?.message ?? error) });
    }
    return;
  }

  if (!model) return;

  if (message.type === "plan") {
    plan = message.plan;
    playing = Boolean(plan);
    resetSim(message.goalieX);
    return;
  }

  if (message.type === "keeper") {
    plan = null;
    playing = false;
    resetSim(message.goalieX);
    return;
  }

  if (message.type === "replay") {
    playing = Boolean(plan);
    resetSim(message.goalieX);
    playing = Boolean(plan);
  }
};
