# The door lies flat over the counter's edge. The hand comes from the left, below the door's front edge, lifts it in an
# arc about its hinge and pushes it shut. The palm stays left of the oven, and turns upright for the last part to fit there.
from math import cos, sin

grip(0.0)
go([0.05, 0.35, 1.05], (0, -1, -0.4), (0, 0, 1))
go([0.085, 0.30, 0.90], (0, -1, 0), (0, 0, 1))
go([0.105, 0.12, 0.905], limit=2)
go([0.11, 0.09, 1.00], limit=2)
for angle in (0.95, 0.7, 0.45):
    x, z = 0.364 - 0.2 * sin(angle) - 0.02 * cos(angle), 0.944 + 0.2 * cos(angle) - 0.02 * sin(angle)
    go([x, 0.105, z], (0, -1, 0), (cos(angle), 0, sin(angle)), limit=1.7)
go([0.31, 0.105, 1.14], (0, -1, 0), (0, 0, 1), limit=2)
print(joint("toaster_oven_main_group_door"), touching("toaster_oven_main"))
go([0.31, 0.105, 1.14], (0.5, -0.85, 0), limit=2)
go([0.40, 0.105, 1.15], limit=2)
print(joint("toaster_oven_main_group_door"), touching("toaster_oven_main"))
photo("CloseToasterOvenDoor", [-0.5, 0.2, 1.4], [0.4, 0.05, 1.05], robot=False)
