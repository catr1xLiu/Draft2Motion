# The hand leans forward, so that it holds each item by its top and still fits under the next shelf. Both go in front of
# their counterparts, because the gap between those is narrower than the bottle.
SHELF = 1.42  # m


def shelve(name, height, lift, x, y):
    grip(0.08)
    item = where(name)
    go([item[0] - 0.08, item[1], height + 0.14], (0.6, 0, -0.8), (0, 1, 0), limit=5)
    go([item[0], item[1] + 0.002, height], limit=4)
    grip(0.0)
    by([-0.02, 0, 0.25], limit=4)
    go([0.22, y, lift], (0.7, 0, -0.7), limit=6)
    go([x, y, lift], limit=4)
    by([0, 0, SHELF + 0.002 - box(name)[0][2]], limit=3)
    grip(0.08)
    by([-0.22, 0, 0.03], limit=4)
    print(box(name), OU.obj_inside_of(env, name, env.cab), env._xy_dist(name, f"cab_{name}"))


shelve("obj1", 1.10, 1.65, 0.43, 0.185)
go([0.10, 0.15, 1.30], limit=4)
shelve("obj2", 0.975, 1.60, 0.41, 0.0)
go([0.12, 0.0, 1.35], limit=3)
photo("CategorizeCondiments", [-0.6, 0.6, 1.8], [0.45, 0.05, 1.5], robot=False)
