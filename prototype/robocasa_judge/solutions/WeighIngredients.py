def pull_nearly_shut(side):
    """Takes an open cabinet door by its free edge, 6 cm above its lower corner, and swings it until it is nearly shut."""
    name = f"{env.cab.name}_{side}doorhinge"
    hinge = local(data.xanchor[model.joint(name).id]) * [1, 1, 0]
    centre = local(data.geom_xpos[model.geom(f"{env.cab.name}_{side}_door_g1").id]) * [1, 1, 0]
    outward = unit(centre - hinge)
    edge = centre + 0.248 * outward + [0, 0, 1.47]
    grip(0.08)
    go(edge + 0.05 * outward, tuple(-outward), (outward[1], -outward[0], 0), limit=4)
    go(edge - 0.025 * outward, limit=2)
    grip(0.0)
    sign = np.sign(data.qpos[model.joint(name).qposadr[0]])
    swing(name, *[sign * angle for angle in (1.2, 1.0, 0.8, 0.6, 0.45, 0.3)])
    grip(0.08)
    by([-0.17, 0, -0.02], limit=3)
    grip(0.0)


def push_shut(y):
    go([0.20, y, 1.47], (1, 0, 0), (0, 0, 1), limit=4)
    go([0.34, y, 1.47], limit=2)
    go([0.45, y, 1.47], limit=2)
    print(joint(env.cab.name))


# The jar is too wide for the fingers, except at its neck.
honey = where("obj") * [1, 1, 0] + [0, 0, 1.535]
lean = unit([0.9, 0, -0.43])
grip(0.08)
go([0.25, honey[1], 1.62], tuple(lean), (0, 1, 0), limit=4)
go(honey - 0.1 * lean, limit=3)
go(honey, limit=2)
grip(0.0)
by([0, 0, 0.03], limit=2)
by([-0.27, 0, 0.02], limit=3)
go([0.20, -0.10, 1.40], limit=3)
go([0.24, -0.049, 1.18], limit=3)
go([0.376, -0.049, 1.14], limit=2)
by([0, 0, 0.990 - box("obj")[0][2]], limit=2)
grip(0.08)
by([-0.12, 0, 0.04], limit=2)
print("on the scale", OU.check_obj_in_receptacle(env, "obj", "digital_scale"), OU.check_obj_upright(env, "obj"))

go([0.0, 0.10, 1.30], limit=3)
go([-0.13, 0.20, 1.47], (0.9, 0.43, 0), (-0.43, 0.9, 0), limit=4)
pull_nearly_shut("left")
push_shut(0.03)
by([-0.25, 0, -0.1], limit=3)
go([-0.05, -0.15, 1.35], limit=3)
go([-0.17, -0.30, 1.47], (0.95, -0.2, 0), (0.2, 0.95, 0), limit=4)
pull_nearly_shut("right")
push_shut(-0.15)
by([-0.2, 0, 0], limit=3)
photo("WeighIngredients", [-0.6, 0.9, 1.7], [0.4, -0.05, 1.15], robot=False)
