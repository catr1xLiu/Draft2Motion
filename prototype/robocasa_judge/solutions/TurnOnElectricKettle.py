# The lever sits under the handle, close to the counter: from the front the wrist hits the kettle, so the hand comes in from
# the handle's side.
direction = unit([0.5, 0.8, -0.35])
target = np.array([0.322, -0.150, 0.970])  # robot base frame, 2 cm above the lever
grip(0.0)
go(target - 0.14 * direction + [0, 0, 0.05], tuple(direction), (0.85, -0.53, 0), limit=5)
go(target - 0.06 * direction, limit=3)
go(target, limit=3)
by([0, 0, -0.04], limit=2)
print(joint("switch"))
photo("TurnOnElectricKettle", [-0.3, -0.5, 1.35], [0.35, -0.12, 1.0], robot=False)
