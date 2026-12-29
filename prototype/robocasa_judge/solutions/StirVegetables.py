# The pot is 20 cm deep, so the spatula has to point down into it. The judge counts the moments in which both vegetables
# slide faster than 1 cm/s while the held spatula touches one.
from math import cos, radians, sin

pot = where("pot")
grip(0.08)
cucumber = where("veg1")  # beside the pot's handle: the hand leans away from it
go([cucumber[0], cucumber[1] - 0.10, 1.12], (0, 0.5, -0.87), (0, 0.87, 0.5))
go([cucumber[0], cucumber[1], 0.95])
grip(0.0)
by([0, -0.03, 0.10])
by([0, 0, 0.20])
go([pot[0], pot[1] - 0.02, 1.24], DOWN, (1, 0, 0))
grip(0.08)
print("cucumber", box("veg1"))
lemon = where("veg2")
go([lemon[0], lemon[1], 1.15], DOWN, (1, 0, 0))
go([lemon[0], lemon[1], 0.955])
grip(0.0)
by([0, 0, 0.30])
go([pot[0], pot[1], 1.24])
grip(0.08)
print(
    "lemon", box("veg2"), OU.check_obj_in_receptacle(env, "veg1", "pot"), OU.check_obj_in_receptacle(env, "veg2", "pot")
)
home()
spatula = where("spatula_g3")
go([0.38, -0.48, 1.30], limit=4)
go([0.42, spatula[1], 1.12], (0.3, 0, -0.95), (0, 1, 0), limit=4)
go([0.435, spatula[1], 0.932], limit=4)
grip(0.0)
wait(0.5)
by([-0.05, 0, 0.003], limit=2)  # away from the toaster, so that the hand can lean the other way
by([-0.08, 0, 0.002], limit=3)
grip(0.05)
by([0, 0, 0.08], limit=2)
spatula = where("spatula_g3")
go([spatula[0] - 0.05, spatula[1], 1.04], (0.8, 0, -0.6), (0, 1, 0), limit=4)
go([spatula[0] + 0.02, spatula[1], 0.937], limit=3)
grip(0.0)
by([-0.03, 0, 0.25], limit=4)
go([0.28, -0.45, 1.33], (-0.1, 0, -0.99), limit=6)
go([0.33, pot[1], 1.33], limit=6)
go([0.33, pot[1], 1.12], limit=4)
print(box("spatula"), OU.check_obj_grasped(env, "spatula"))
for turn in range(4):
    for x, y in ((0.33, 0.05), (0.30, 0.0), (0.33, -0.05), (0.36, 0.0)):
        go([x, pot[1] + y, 1.08], limit=1.5)
    print(env.success_time, OU.check_obj_grasped(env, "spatula"))
    if passed():
        break
photo("StirVegetables", [0.0, -0.2, 1.6], [0.37, -0.2, 1.0], robot=False)
