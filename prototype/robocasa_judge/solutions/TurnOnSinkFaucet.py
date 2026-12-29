# The closed fingers go into the 6 cm gap between the tap and its lever, pointing forward, and push the lever's tip right.
grip(0.0)
go([0.50, -0.10, 1.20], (1, 0, -0.3), (0, 0, 1))
go([0.60, -0.034, 1.09], (1, 0, 0), (0, 0, 1))
go([0.715, -0.034, 1.075])
go([0.715, -0.12, 1.07], limit=3)
tap = where("sink_main_group_g12")
photo("TurnOnSinkFaucet", tap + [-0.6, -0.5, 0.4], tap, robot=False)
