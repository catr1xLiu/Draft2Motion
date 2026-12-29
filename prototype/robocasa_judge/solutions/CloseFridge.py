# The open door points at the robot. The hand goes around its outer edge and pushes it along the arc from outside, near the
# middle of the door.
from math import cos, sin

hinge = local(data.xanchor[model.joint("fridge_right_group_fridge_door_joint").id])
grip(0.0)
go([0.20, -0.30, 1.30], (0.6, -0.5, -0.6), (0, 1, 0), limit=4)
go([0.20, -0.48, 1.25], (0.9, 0.3, 0), (0, 0, 1), limit=6)
go([0.34, -0.43, 1.25], (0.7, 0.7, 0), (0, 0, 1), limit=4)
for turned in (0.25, 0.5, 0.75, 1.0, 1.2, 1.35, 1.45, 1.54, 1.6):  # rad, from the open door
    point = (max(sin(turned), 0.7), max(cos(turned), 0.0), 0) if turned < 1 else (1, 0, 0)
    go([hinge[0] - 0.30 * cos(turned), hinge[1] + 0.30 * sin(turned), 1.25], point, (0, 0, 1), limit=2.5)
    if passed():
        break
print(joint("fridge_door"))
photo("CloseFridge", [-1.2, 0.6, 1.7], [0.4, -0.3, 1.1], robot=False)
