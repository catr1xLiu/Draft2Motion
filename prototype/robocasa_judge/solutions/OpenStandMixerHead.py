# The head turns about an axis through its rear end, along x. A closed hand hooks under the nose and follows the arc.
from math import cos, sin

hinge = model.joint("stand_mixer_left_group_head_joint").id
_, hinge_y, hinge_z = local(data.xanchor[hinge])
grip(0.0)
go([0.12, -0.13, 1.137], (1, 0, 0), (0, 1, 0), limit=4)
go([0.30, -0.13, 1.137], limit=3)
print(touching())
for angle in (0.2, 0.45, 0.7, 0.95, 1.2, 1.4, 1.6):  # rad
    y, z = -0.243, 0.075  # of the fingertips from the hinge, with the head down
    go([0.29, hinge_y + y * cos(angle) + z * sin(angle), hinge_z - y * sin(angle) + z * cos(angle)], limit=2)
print(joint("head_joint"))
photo("OpenStandMixerHead", [-0.4, -0.7, 1.6], [0.3, 0, 1.1], robot=False)
