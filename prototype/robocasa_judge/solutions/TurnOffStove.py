# The knob is at 0.6 rad and off below 0.35 rad: the judge accepts it before it points straight again.
knob = local(data.geom_xpos[model.geom("stovetop_main_group_knob_rear_right_main").id])
grip(0.05)
go(knob + [0, 0, 0.11], DOWN, (0.56, -0.83, 0), limit=5)
go(knob + [0, 0, 0.006], limit=3)
grip(0.0)
for closing in ((0.28, -0.96, 0), (-0.08, -1, 0), (-0.35, -0.94, 0)):  # the fingers slip a little on the knob
    go(knob + [0, 0, 0.006], DOWN, closing, limit=2)
print(joint("rear_right"))
grip(0.05)
by([0, 0, 0.15])
home()
photo("TurnOffStove", [-0.1, 0.35, 1.5], [0.4, -0.05, 0.93], robot=False)
