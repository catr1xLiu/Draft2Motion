handle = where("obj") * [1, 1, 0] + [-0.004, -0.058, 0.978]
lean = unit([0, 0.7, -0.72])
grip(0.05)
go(handle - 0.14 * lean, tuple(lean), (1, 0, 0), limit=5)
go(handle, limit=3)
grip(0.0)
by([-0.03, -0.03, 0.09], limit=2)

# Turn the hand so that the handle points at the robot and the hand stays clear of the spout.
target = np.array([0.325, -0.033, 0.989])
go([0.17, -0.10, 1.09], tuple(unit([0.5, 0.5, -0.72])), (0.7, -0.7, 0), limit=2)
go([0.17, target[1], 1.08], tuple(unit([0.7, 0, -0.72])), (0, -1, 0), limit=3)
go([target[0] - 0.045, target[1], 1.065], limit=3)
go([target[0] - 0.045, target[1], 1.045], limit=2)
grip(0.05)
by([-0.12, 0, 0.05], limit=2)
by([-0.15, -0.12, 0.15], limit=3)
photo("CoffeeSetupMug", [-0.2, -0.5, 1.3], [0.3, 0, 1.0], robot=False)
