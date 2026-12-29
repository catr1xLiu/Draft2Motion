# The mug ends with its handle at the front left of the machine: with the handle straight at the robot, the elbow would
# have to fold beyond its limit.
low, high = box("obj")
handle = np.array([low[0] + 0.019, 0.0185, 1.475])
lean = unit([0.75, 0, -0.66])
grip(0.05)
go(handle - 0.16 * lean, tuple(lean), (0, 1, 0), limit=5)
go(handle, limit=3)
grip(0.0)
by([0, 0, 0.03], limit=2)
by([-0.27, 0, 0.03], limit=3)

yaw = np.radians(-50)
turn = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
direction = turn @ lean
go([0.20, 0.22, 1.40], tuple(direction), tuple(turn @ np.array([0, 1, 0])), limit=4)
hold = where("obj") - hand()
above_tray = hand()[2] - box("obj")[0][2] + 0.963
target = np.array([0.342, 0.032]) - hold[:2]
start = target - 0.12 * unit(direction * [1, 1, 0])[:2]
go([*start, 1.15], limit=4)
go([*start, above_tray], limit=3)
go([*target, above_tray], limit=3)
by([0, 0, -0.008], limit=2)
grip(0.05)
by([-0.08, 0.10, 0.04], limit=3)
print("placed", env.coffee_machine.check_receptacle_placement_for_pouring(env, "obj"))

button = np.array([0.415, 0.004, 1.200])  # the round one in the middle
direction = unit([0.95, 0, -0.3])
grip(0.0)
go([0.24, 0.10, 1.28], tuple(direction), (0, 1, 0), limit=4)
go(button - 0.09 * direction, limit=3)
go(button, limit=2)
print("turned on", env.coffee_machine._turned_on)
by([-0.22, 0, 0.12], limit=2)
by([-0.05, 0.12, 0.05], limit=2)
photo("PrepareCoffee", [-0.3, -0.6, 1.4], [0.4, 0, 1.05], robot=False)
