# The whisk lies half under the counter. It is pulled out by its handle, turned to lie along the drawer, and then lifted.
grip(0.06)
go([0.03, 0.338, 1.0], DOWN, (0, 1, 0), limit=5)
go([0.042, 0.338, 0.86], limit=4)
go([0.042, 0.338, 0.754], limit=4)
grip(0.0)
by([-0.08, 0, 0.05], limit=3)
grip(0.06)
by([0, 0, 0.08], limit=2)
whisk = env.obj_body_id["obj"]
parts = [g for g in range(model.ngeom) if model.geom(g).name.startswith("obj_g")]
centres = np.array([local(data.geom_xpos[g]) for g in parts])
handle = centres[np.argmin(centres[:, 0])]
along = unit(centres[np.argmax(np.linalg.norm(centres - handle, axis=1))] - handle)
grasp = handle + 0.035 * along
go([grasp[0], grasp[1], 0.85], DOWN, (-along[1], along[0], 0), limit=5)
go([grasp[0], grasp[1], handle[2] - 0.014], limit=3)  # below the handle's middle, or the fingers slip off it
grip(0.0)
wait(0.3)
by([0, 0, 0.05], limit=2)
go([-0.01, 0.34, 0.82], DOWN, (-0.55, 0.83, 0), limit=3)
go([-0.02, 0.34, 0.86], DOWN, (-0.8, 0.6, 0), limit=3)
by([0, 0, 0.24], limit=4)
print(box("obj"))
go([0.24, 0.32, hand()[2]], limit=4)
by([0, 0, 0.925 - box("obj")[0][2]], limit=3)  # the counter is at 0.92 m
grip(0.08)
by([-0.05, 0, 0.27], limit=4)
photo("PickPlaceDrawerToCounter", [-0.3, 0.7, 1.6], [0.1, 0.3, 0.9], robot=False)
