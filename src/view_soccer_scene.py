import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCENE_PATH = ROOT / "scenes" / "soccer_goal.xml"


def setup_scene(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    mujoco.mj_resetDataKeyframe(model, data, 0)
    data.qpos[:3] = np.array([0.0, 3.25, 0.79])
    data.qpos[3:7] = np.array([0.70710678, 0.0, 0.0, -0.70710678])
    data.ctrl[:] = model.key_ctrl[0]

    ball_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")
    ball_qpos = model.jnt_qposadr[ball_joint]
    ball_qvel = model.jnt_dofadr[ball_joint]

    data.qpos[ball_qpos:ball_qpos + 3] = np.array([0.65, -4.0, 0.35])
    data.qpos[ball_qpos + 3:ball_qpos + 7] = np.array([1.0, 0.0, 0.0, 0.0])
    data.qvel[ball_qvel:ball_qvel + 6] = np.array([-0.45, 5.9, 1.35, 0.0, 0.0, 0.0])


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    setup_scene(model, data)
    mujoco.mj_forward(model, data)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            step_start = time.time()
            mujoco.mj_step(model, data)
            viewer.sync()
            sleep_for = model.opt.timestep - (time.time() - step_start)
            if sleep_for > 0:
                time.sleep(sleep_for)


if __name__ == "__main__":
    main()
