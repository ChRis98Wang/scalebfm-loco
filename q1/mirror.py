"""Augment Q1 training references by reflecting across the world XZ plane.

Swap limb names, reflect polar vectors with D=diag(1,-1,1), and use -D
for axial vectors. The simulator always solves the original robot anew.
"""

import mujoco
import numpy as np
import torch

from policy import XML
from sim import state


def joint_map():
    m = mujoco.MjModel.from_xml_path(str(XML))
    names = [m.joint(i).name for i in range(1, 23)]

    def opposite(name):
        if name.startswith("left_"):
            return "right_" + name[5:]
        if name.startswith("right_"):
            return "left_" + name[6:]
        return name

    swap = [names.index(opposite(name)) for name in names]
    axis = m.jnt_axis[1:]
    reflected = axis[swap] * [-1, 1, -1]
    sign = np.sign((reflected * axis).sum(-1))
    if not np.allclose(reflected, axis * sign[:, None]):
        raise ValueError("Unsupported Q1 hinge axes")
    bounds = np.sort(m.jnt_range[1:][swap] * sign[:, None], axis=-1)
    if not np.allclose(bounds, m.jnt_range[1:]):
        raise ValueError("Asymmetric Q1 joint limits")
    return swap, sign


def reflect(q, v):
    swap, signs = joint_map()
    D = q.new_tensor([1, -1, 1])
    sign = q.new_tensor(signs)
    joints = q[..., 7:][..., swap] * sign
    speed = v[..., 6:][..., swap] * sign
    pose = torch.cat((q[..., :3] * D, q[..., 3:4], -q[..., 4:7] * D, joints), -1)
    velocity = torch.cat((v[..., :3] * D, -v[..., 3:6] * D, speed), -1)
    return pose, velocity


def augment(lib, fk):
    count = len(lib.q)
    pose, velocity = reflect(lib.q, lib.v)
    pos, rot = fk(state(pose, velocity))
    lib.q = torch.cat((lib.q, pose))
    lib.v = torch.cat((lib.v, velocity))
    lib.P = torch.cat((lib.P, pos))
    lib.M = torch.cat((lib.M, rot))
    lib.names += [name + "@mirror" for name in lib.names]
    lib.ranges += [(i + count, j + count) for i, j in lib.ranges]
