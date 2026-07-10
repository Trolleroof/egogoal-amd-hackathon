"""Load and view dm_control's actual soccer environment.

Uses the upstream `dm_control.locomotion.soccer` package directly
(https://github.com/google-deepmind/dm_control/tree/main/dm_control/locomotion/soccer)
instead of a hand-built scene, so the pitch, goals, ball, and walkers all
come straight from dm_control.
"""

import numpy as np
from dm_control import viewer
from dm_control.locomotion import soccer


def make_environment():
    return soccer.load(
        team_size=1,
        time_limit=45.0,
        disable_walker_contacts=False,
        enable_field_box=True,
        terminate_on_goal=False,
    )


def random_policy(time_step):
    del time_step
    return [
        np.random.uniform(-1.0, 1.0, size=spec.shape)
        for spec in env.action_spec()
    ]


if __name__ == "__main__":
    env = make_environment()
    # viewer.launch blocks until the user closes the window, then returns
    # control cleanly instead of the process just stopping mid-sim.
    viewer.launch(env, policy=random_policy)
