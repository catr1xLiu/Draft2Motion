# The shelf is above the hand's natural height, so the shaker is held from the front, with the hand level.
item = where("obj")
grip(0.08)
go([0.25, item[1], 1.05], (0.93, 0, -0.37), (0, 1, 0), limit=5)
go([item[0], item[1], 0.985], limit=4)
grip(0.0)
by([-0.05, 0, 0.12], limit=3)
go([0.22, -0.35, 1.52], (1, 0, 0), (0, 1, 0), limit=5)
bottom = box("obj")[0][2]
go([0.30, -0.25, hand()[2] + 1.435 - bottom], limit=3)  # the shelf is at 1.42 m
go([0.55, -0.25, hand()[2]], limit=4)
by([0, 0, -0.01], limit=1)
grip(0.08)
by([-0.30, 0, 0.02], limit=4)
print(OU.obj_inside_of(env, "obj", env.cab), OU.gripper_obj_far(env))
photo("PickPlaceCounterToCabinet", [-0.3, -0.4, 1.6], [0.6, -0.25, 1.5], robot=False)
