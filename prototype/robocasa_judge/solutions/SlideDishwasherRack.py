# The hand reaches over the open door and pushes the front wall of the top rack.
grip(0.0)
go([0.10, 0.33, 0.85], (0.8, 0, -0.6), (0, 1, 0))
go([0.22, 0.33, 0.62], (0.9, 0, -0.45), (0, 1, 0))
go([0.42, 0.33, 0.60])
go([0.54, 0.33, 0.60], limit=2)
photo("SlideDishwasherRack", [-0.6, 1.1, 1.2], [0.3, 0.33, 0.55], robot=False)
