# Only the centre of each bun and sausage has to be over its plate, so they may stick out over the rim. The fingers close
# across the long side, which is each object's own y axis, and open just wide enough to fit beside its neighbours.
def carry(name, plate, offset, depth=0.0, width=0.08):
    for attempt in range(2):
        long = local_direction(data.xmat[env.obj_body_id[name]].reshape(3, 3)[:, 1])
        across = unit([long[1], -long[0], 0])
        across = across if across[0] > 0 else -across
        item = where(name)
        grip(width)
        go([item[0], item[1], 1.13], DOWN, across, limit=5)
        go([item[0], item[1], item[2] + depth], limit=3)
        grip(0.0)
        by([0, 0, 0.2], limit=2)
        held = where(name) - hand()
        if held[2] > -0.1:
            break
    target = where(plate)[:2] + np.array(offset) - held[:2]
    go([*target, 1.12], limit=5)
    go([*target, 0.98], limit=3)
    grip(0.08)
    by([0, 0, 0.15], limit=2)
    print(name, OU.check_obj_in_receptacle(env, name, plate), where(name) - where(plate))


carry("sausage1", "plate2", (-0.04, -0.03), -0.02, 0.05)
carry("sausage2", "plate1", (0.0, -0.04), -0.01, 0.055)
carry("hotdog_bun2", "plate2", (0.03, 0.03), -0.02)
carry("hotdog_bun1", "plate1", (0.0, 0.04), -0.01)
home()
photo("PortionHotDogs", [-0.1, 0.0, 1.7], [0.5, 0.0, 0.95], robot=False)
