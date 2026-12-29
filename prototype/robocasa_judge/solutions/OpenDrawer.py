# "Right" is the drawer in front of the robot's right side. It counts as open once it is out by 32 cm or so.
handle = local(data.geom_xpos[model.geom("stack_3_main_group_3_door_handle_g1").id])
grip(0.06)
go([handle[0] - 0.12, handle[1] + 0.015, 0.90], (0.9, 0, -0.43), (0, 0, 1), limit=5)
go(handle - [0.08, 0, 0], (1, 0, 0), (0, 0, 1), limit=4)
go(handle, limit=3)
grip(0.0)
for x in (0.15, 0.05, -0.05, -0.10):
    go([x, handle[1], handle[2]], limit=3)
print(env.drawer.get_door_state(env=env))
grip(0.06)
by([-0.04, 0, 0])
photo("OpenDrawer", [-0.4, 0.6, 1.9], [0.1, -0.4, 0.8], robot=False)
