# Eggplant, carrot, cucumber and potato take the peeler; garlic, broccoli and avocado take the knife.
# The peeler's handle is thick and tapered: the fingers hold it only when they reach the bottom of the drawer, 2 cm from
# its middle. They go down in small steps, so as not to sweep it away.
peeler = where("peeler") * [1, 1, 0] + [-0.008, 0.0105, 0]
grip(0.08)
go(peeler + [0, 0, 0.95], DOWN, (0.35, 0.94, 0), limit=5)
for z in (0.86, 0.82, 0.79, 0.75):
    go(peeler + [0, 0, z], limit=2)
grip(0.0)
by([0, 0, 0.03], limit=2)
by([0, 0, 0.04], limit=2)
by([-0.09, 0.02, 0], limit=2)  # clear of the edge of the counter
by([0, 0, 0.08], limit=2)
by([0, 0, 0.12], limit=2)
go([0.20, -0.40, 1.08], limit=3)
go([0.365, -0.49, 1.08], limit=3)
by([0, 0, 0.945 - box("peeler")[0][2]], limit=3)
grip(0.08)
by([0, 0, 0.1], limit=2)
by([-0.12, 0.17, 0.2], limit=3)
home()
photo("CuttingToolSelection", [-0.1, -0.45, 1.6], [0.4, -0.42, 0.95], robot=False)
