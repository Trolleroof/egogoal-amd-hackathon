from pathlib import Path

import mujoco
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SCENE_PATH = ROOT / "scenes" / "soccer_goal.xml"
OUTPUT_DIR = ROOT / "outputs"


def setup_g1(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    mujoco.mj_resetDataKeyframe(model, data, 0)
    data.qpos[:3] = np.array([0.0, 3.25, 0.79])
    data.qpos[3:7] = np.array([0.70710678, 0.0, 0.0, -0.70710678])
    data.ctrl[:] = model.key_ctrl[0]


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    setup_g1(model, data)

    output_path = OUTPUT_DIR / "soccer_scene.png"
    OUTPUT_DIR.mkdir(exist_ok=True)

    ball_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ball")
    pelvis_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    ball_qpos = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")]
    ball_qvel = model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")]

    data.qpos[ball_qpos:ball_qpos + 3] = np.array([0.65, -4.0, 0.35])
    data.qpos[ball_qpos + 3:ball_qpos + 7] = np.array([1.0, 0.0, 0.0, 0.0])
    data.qvel[ball_qvel:ball_qvel + 6] = np.array([-0.45, 5.9, 1.35, 0.0, 0.0, 0.0])

    mujoco.mj_forward(model, data)
    for _ in range(int(2.5 / model.opt.timestep)):
        mujoco.mj_step(model, data)

    try:
        renderer = mujoco.Renderer(model, height=720, width=1280)
        renderer.update_scene(data, camera="overview")
        Image.fromarray(renderer.render()).save(output_path)
        print(output_path)
    except Exception as exc:
        print(f"render_skipped={exc}")
    print(f"ball={data.xpos[ball_body]}")
    print(f"pelvis={data.xpos[pelvis_body]}")


if __name__ == "__main__":
    main()
