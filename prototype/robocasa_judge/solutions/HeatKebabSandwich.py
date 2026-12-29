# Only contact with the rack counts, not with the oven's floor. The "door" need only be less than 90% open, and the timer
# past 10% of its range.
from math import cos, radians, sin


def leaning(degrees):
    return (cos(radians(degrees)), 0, -sin(radians(degrees)))


# The hand can take the kebab off the plate only from steeply above, and can enter the oven only nearly level. So it lays
# the kebab on the open door first, and takes it again from there.
along = unit([0.92, 0.35, 0])
steep = along * cos(radians(58)) - np.array([0, 0, sin(radians(58))])
kebab = np.array([0.340, 0.048, 0.948])
grip(0.06)
go(kebab - 0.10 * steep, tuple(steep), (-along[1], along[0], 0), limit=4)
go(kebab, limit=2)
grip(0.0)
by([-0.03, 0, 0.12], limit=2)
go([0.24, -0.40, 1.15], leaning(55), (0, 1, 0), limit=4)
go([0.33, -0.40, 1.075], limit=2)
by([0, 0, -0.02], limit=1)
grip(0.05)
by([-0.02, 0, 0.08], limit=2)

middle = where("kebab") * [1, 1, 0] + [0, 0, 0.992]
grip(0.06)
go(middle - 0.08 * np.array(leaning(28)), leaning(28), (0, 1, 0), limit=3)
go(middle, limit=2)
grip(0.0)
by([-0.06, 0, 0.07], limit=2)
go([0.22, -0.38, 1.075], leaning(12), limit=2)
go([0.30, -0.38, 1.075], limit=2)
go([0.485, -0.385, 1.072], limit=3)
by([0, 0, -0.012], limit=1)
grip(0.05)
by([-0.12, 0, 0.012], limit=2)
by([-0.12, 0, 0.02], limit=2)
print("kebab", touching("kebab"))

go([0.19, 0.0, 1.31], limit=3)
along = unit([0.87, -0.48, 0])
steep = along * cos(radians(35)) - np.array([0, 0, sin(radians(35))])
baguette = np.array([0.418, 0.161, 0.946])
grip(0.08)
go(baguette - 0.12 * steep, tuple(steep), (0.48, 0.87, 0), limit=4)
go(baguette, limit=3)
grip(0.0)
by([-0.03, 0, 0.12], limit=2)
go([0.20, 0.0, 1.18], limit=3)
go([0.20, -0.27, 1.12], leaning(18), (0, 1, 0), limit=4)
go([0.24, -0.275, 1.09], limit=2)
go([0.36, -0.275, 1.09], limit=2)
go([0.45, -0.275, 1.085], limit=3)
by([0, 0, -0.01], limit=1)
grip(0.08)
by([-0.12, 0, 0.012], limit=2)
by([-0.14, 0, 0.03], limit=2)
print("baguette", touching("baguette"), "kebab", touching("kebab"))
photo("HeatKebabSandwich_inside", [-0.3, 0.3, 1.4], [0.4, -0.35, 1.05], robot=False)

# The door lies flat. Closed fingers go in between it and its handle, lift it, and push it shut.
door = "toaster_oven_main_group_door_joint"


def below_door(angle, along_door=0.175, clearance=0.014):
    hinge = local(data.xanchor[model.joint(door).id])
    x = hinge[0] - along_door * sin(angle) - clearance * cos(angle)
    return np.array([x, -0.31, hinge[2] + along_door * cos(angle) - clearance * sin(angle)])


by([-0.05, 0, 0.1], limit=2)
grip(0.0)
go([0.02, -0.30, 1.10], (1, 0, 0), (0, 1, 0), limit=4)
go(below_door(1.57) - [0.085, 0, 0], limit=3)
go(below_door(1.57), limit=2)
for angle in (1.35, 1.15, 0.95, 0.75, 0.55, 0.4):
    upward = min(0.4, (1.57 - angle) / 2)
    go(below_door(angle), (cos(upward), 0, sin(upward)), (0, 1, 0), limit=2)
start = hand()
go(start + [0.05, 0, 0], (1, 0, 0), (0, 1, 0), limit=2)
go(start + [0.09, 0, 0], limit=2)
print("door", joint(door))
by([-0.12, 0, 0.09], limit=2)

knob = local(data.geom_xpos[model.geom("toaster_oven_main_group_knob_time_main").id])
grip(0.05)
go(knob - [0.12, 0, 0], (1, 0, 0), (0, 1, 0), limit=3)
go(knob, limit=2)
go(knob, limit=1)
grip(0.0)
for angle in (20, 40, 60, 75):
    go(knob - [0.002, 0, 0], (1, 0, 0), (0, cos(radians(angle)), sin(radians(angle))), limit=2)
print("time", env.toaster_oven.get_state()["time"])
grip(0.05)
by([-0.12, 0, 0.02], limit=2)
home()
photo("HeatKebabSandwich", [-0.3, -0.15, 1.35], [0.45, -0.32, 1.08], robot=False)
