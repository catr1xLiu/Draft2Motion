# The pan is too heavy to hold level by its handle, so the hand grips the rim on the robot's right, which also leads the
# way to the plate. The robot must never touch the food, and any burner will do for the empty pan.
def tilt(position, degrees, limit=3):
    angle = np.radians(degrees)
    pointing, closing = (0, -np.sin(angle), -np.cos(angle)), (0, np.cos(angle), -np.sin(angle))
    go(position, pointing, closing, limit=limit)


pan = where("vegetable_container")
rim = np.array([pan[0], pan[1] - 0.110, 0.955])
grip(0.04)
go(rim + [0, 0, 0.14], DOWN, (0, 1, 0), limit=5)
go(rim, limit=3)
grip(0.0)
by([0, 0, 0.10], limit=3)
go([0.36, -0.30, 1.15], limit=5)
go([0.30, -0.70, 1.17], limit=5)

# Tip the pan over the plate, until it is almost upside down: its lip holds the food back for a long time.
for degrees in (20, 40, 65):
    tilt([0.30, -0.70, 1.17], degrees)
tilt([0.30, -0.62, 1.20], 80)
tilt([0.30, -0.62, 1.22], 105)
tilt([0.30, -0.50, 1.24], 120)
wait(1)
tilt([0.30, -0.48, 1.24], 135)
wait(1)
tilt([0.30, -0.48, 1.24], 150)
wait(1)
tilt([0.30, -0.45, 1.24], 165, limit=2)
wait(1)
print("on the plate", OU.check_obj_in_receptacle(env, "vegetable", "plate"), where("vegetable") - where("plate"))

go([0.30, -0.45, 1.30], limit=2)
for degrees in (130, 90, 45, 0):
    tilt([0.33, -0.42, 1.28], degrees)
go([0.426, -0.324, 1.06], limit=4)  # above the front right burner
go([0.426, -0.324, 0.97], limit=3)
grip(0.05)
by([0, 0, 0.15], limit=3)
by([-0.1, 0.1, 0.15], limit=3)
photo("PanTransfer", [-0.4, -0.6, 1.5], [0.4, -0.3, 1.0], robot=False)
