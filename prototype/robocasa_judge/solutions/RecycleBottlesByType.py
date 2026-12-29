# Every bottle from the middle has to end within 30 cm of one of the samples of its group. The third middle bottle is
# plastic in this scene.
direction = unit([0.9, 0, -0.43])


def move(name, target, height):
    bottle = where(name)
    grasp = np.array([bottle[0], bottle[1], 0.92 + height])  # the counter is at 0.92 m
    grip(0.08)
    go(grasp - 0.13 * direction, tuple(direction), (0, 1, 0), limit=5)
    go(grasp, limit=3)
    grip(0.0)
    by([-0.02, 0, 0.05], limit=2)
    go([*target, hand()[2]], limit=5)
    by([0, 0, 0.922 - box(name)[0][2]], limit=2)
    grip(0.08)
    by(-0.15 * direction + [0, 0, 0.02], limit=3)
    print(name, where(name))


move("mystery_middle", (0.45, -0.45), 0.10)
move("bottle_plastic_middle", (0.60, -0.35), 0.10)
move("bottle_glass_middle", (0.50, 0.25), 0.12)
by([-0.1, 0, 0.1], limit=2)
photo("RecycleBottlesByType", [-0.3, 0.0, 1.9], [0.5, -0.05, 0.95], robot=False)
