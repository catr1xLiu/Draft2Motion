# Each door is pulled by its handle along its arc to about 45 degrees, then pushed wide from the inside.
# The hand must leave the handle below the door, because the door closes again if the arm brushes it on the way out.
def pull(door, side):  # side: 1 if the door is hinged on the left, -1 on the right
    grip(0.08)
    x, y, _ = where(f"cab_main_main_group_{door}_door_handle_g1")
    go([x - 0.07, y, 1.50], (1, 0, 0), (0, 1, 0))
    go([x, y, 1.50])
    grip(0.0)
    swing(f"cab_main_main_group_{door}doorhinge", *(-0.17 * side * step for step in range(1, 6)))
    grip(0.08)
    x, y, z = hand()
    go([x - 0.05, y + 0.05 * side, z])
    go([x - 0.05, y + 0.05 * side, 1.15])


pull("left", 1)
go([0.10, -0.10, 1.13], (1, 0, 0), (0, 1, 0), limit=3)
go([0.05, -0.10, 1.42], limit=3)
go([0.0, 0.30, 1.46], limit=4)
print(joint("cab_main"))
go([0.05, 0.05, 1.25], limit=3)
pull("right", -1)
go([0.10, -0.10, 1.13], (1, 0, 0), (0, 1, 0), limit=3)
go([0.05, -0.10, 1.42], limit=3)
go([0.0, -0.50, 1.46], limit=4)
print(joint("cab_main"))
photo("OpenCabinet", [-1.2, -0.1, 1.6], [0.4, -0.1, 1.6], robot=False)
