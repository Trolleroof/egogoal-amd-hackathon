"""dm_control soccer environment with Unitree G1 walkers.

Assembles the same `Task` / `RandomizedPitch` / `SoccerBall` pieces that
`dm_control.locomotion.soccer.load(..., walker_type=WalkerType.HUMANOID)`
uses, but swaps in `G1Walker` (src/g1_walker.py) instead of dm_control's
built-in CMU humanoid.
"""

import numpy as np
from dm_control import composer
from dm_control import viewer
from dm_control.locomotion import soccer
from dm_control.locomotion.soccer import team as soccer_team

from g1_walker import G1Walker

_MIN_AREA_PER_PLAYER = 100.0
_MAX_AREA_PER_PLAYER = 350.0


def _area_to_size(area, aspect_ratio=0.75):
  return np.sqrt([area / aspect_ratio, area * aspect_ratio]) / 2.


def make_players(team_size):
  players = []
  for i in range(team_size):
    home = G1Walker(name=f"home{i}", marker_rgba=soccer.RGBA_BLUE)
    players.append(soccer_team.Player(soccer_team.Team.HOME, home))
    away = G1Walker(name=f"away{i}", marker_rgba=soccer.RGBA_RED)
    players.append(soccer_team.Player(soccer_team.Team.AWAY, away))
  return players


def make_environment(team_size=1, time_limit=45.0, enable_field_box=True):
  num_walkers = team_size * 2
  min_size = _area_to_size(_MIN_AREA_PER_PLAYER * num_walkers)
  max_size = _area_to_size(_MAX_AREA_PER_PLAYER * num_walkers)

  task = soccer.Task(
      players=make_players(team_size),
      arena=soccer.RandomizedPitch(
          min_size=min_size,
          max_size=max_size,
          field_box=enable_field_box,
          goal_size=soccer.MINI_FOOTBALL_GOAL_SIZE),
      ball=soccer.regulation_soccer_ball(),
      disable_walker_contacts=False,
  )
  return composer.Environment(task=task, time_limit=time_limit)


def random_policy(time_step):
  del time_step
  return [
      np.random.uniform(spec.minimum, spec.maximum)
      for spec in env.action_spec()
  ]


if __name__ == "__main__":
  env = make_environment()
  # viewer.launch blocks until the window is closed, then returns control
  # cleanly instead of the process just stopping mid-simulation.
  viewer.launch(env, policy=random_policy)
