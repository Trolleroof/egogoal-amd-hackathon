"""A dm_control `Walker` wrapping the Unitree G1 MJCF for use in
`dm_control.locomotion.soccer`.

Follows the same pattern as dm_control's own `locomotion.walkers.ant.Ant`
(a minimal `legacy_base.Walker` subclass) so the G1 can be dropped into the
soccer `Task`/`Player` machinery in place of the built-in BoxHead/Humanoid.
"""

from pathlib import Path

import numpy as np
from dm_control import composer
from dm_control import mjcf
from dm_control.locomotion.walkers import base
from dm_control.locomotion.walkers import legacy_base

_XML_PATH = Path(__file__).resolve().parents[1] / "models" / "unitree_g1" / "g1.xml"


class G1Walker(legacy_base.Walker):
  """Unitree G1 humanoid walker for the soccer task."""

  def _build(self, name="g1", marker_rgba=None, initializer=None):
    super()._build(initializer=initializer)
    self._mjcf_root = mjcf.from_path(str(_XML_PATH))
    if name:
      self._mjcf_root.model = name

    # Composer's attachment mechanism adds its own freejoint on the walker's
    # attachment frame; a body-level freejoint is only legal at the top of
    # the tree, so the one baked into g1.xml's pelvis must be removed here.
    pelvis = self._mjcf_root.find("body", "pelvis")
    floating_base = pelvis.find("joint", "floating_base_joint")
    if floating_base is not None:
      floating_base.remove()

    if marker_rgba is not None:
      for geom in self.marker_geoms:
        geom.set_attributes(rgba=marker_rgba)

    head = self._mjcf_root.find("body", "torso_link")
    self._egocentric_camera = head.add(
        "camera", name="egocentric", pos=[0.1, 0, 0.15],
        xyaxes=[0, -1, 0, 0, 0, 1], fovy=90)

    # dm_control's generic Walker observables (veloc_forward/strafe/up) read
    # `mjcf_model.sensor.velocimeter`, which g1.xml does not define.
    pelvis_site = self._mjcf_root.find("site", "imu_in_pelvis")
    self._mjcf_root.sensor.add(
        "velocimeter", name="velocimeter", site=pelvis_site)

    self._prev_action = np.zeros(shape=self.action_spec.shape,
                                  dtype=self.action_spec.dtype)

  def initialize_episode(self, physics, random_state):
    del random_state
    self._prev_action = np.zeros_like(self._prev_action)

  def apply_action(self, physics, action, random_state):
    super().apply_action(physics, action, random_state)
    self._prev_action[:] = action

  @property
  def mjcf_model(self):
    return self._mjcf_root

  @property
  def upright_pose(self):
    return base.WalkerPose()

  @property
  def marker_geoms(self):
    return [self._mjcf_root.find("geom", "logo_link_collision")] \
        if self._mjcf_root.find("geom", "logo_link_collision") else []

  @composer.cached_property
  def actuators(self):
    return tuple(self._mjcf_root.find_all("actuator"))

  @composer.cached_property
  def root_body(self):
    return self._mjcf_root.find("body", "pelvis")

  @composer.cached_property
  def observable_joints(self):
    return [actuator.joint for actuator in self.actuators]

  @composer.cached_property
  def end_effectors(self):
    return (
        self._mjcf_root.find("body", "left_wrist_yaw_link"),
        self._mjcf_root.find("body", "right_wrist_yaw_link"),
        self._mjcf_root.find("body", "left_ankle_roll_link"),
        self._mjcf_root.find("body", "right_ankle_roll_link"),
    )

  @composer.cached_property
  def ground_contact_geoms(self):
    feet = (
        self._mjcf_root.find("body", "left_ankle_roll_link"),
        self._mjcf_root.find("body", "right_ankle_roll_link"),
    )
    geoms = []
    for foot in feet:
      geoms.extend(foot.find_all("geom"))
    return tuple(geoms)

  @property
  def egocentric_camera(self):
    return self._egocentric_camera

  def aliveness(self, physics):
    return (physics.bind(self.root_body).xmat[-1] - 1.) / 2.

  @property
  def prev_action(self):
    return self._prev_action
