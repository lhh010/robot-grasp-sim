# Robot model sources

The three MuJoCo models share the revision in [UPSTREAM_COMMIT](UPSTREAM_COMMIT) from Google DeepMind MuJoCo Menagerie.

| Model | Upstream directory at the pinned revision | Local license |
|---|---|---|
| Franka Emika Panda | [franka_emika_panda](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/franka_emika_panda) | [LICENSE](LICENSE) |
| AgileX PiPER | [agilex_piper](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/agilex_piper) | [MIT](agilex_piper/LICENSE) |
| Universal Robots UR5e | [universal_robots_ur5e](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/universal_robots_ur5e) | [BSD-3-Clause](universal_robots_ur5e/LICENSE) |

The PiPER and UR5e directories contain upstream robot XML, mesh assets and license notices. The shared experiment constructs the workcell, PiPER riser and a project-specific parallel gripper on the UR5e attachment site in memory. Parallel80 is a simplified simulation tool, with no claim of equivalence to any commercial gripper. See [robot_adapter.py](../robot_adapter.py).
