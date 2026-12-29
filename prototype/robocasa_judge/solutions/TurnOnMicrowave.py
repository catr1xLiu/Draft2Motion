# Touching the start button switches the microwave on; the hand then has to back away from the button.
button = np.array([0.317, -0.27, 1.533])  # robot base frame
grip(0.0)
go(button - [0.117, 0, 0], (1, 0, 0), (0, 1, 0), limit=6)
go(button + [0.018, 0, 0], limit=3)
print(env.microwave.get_state())
by([-0.15, 0, 0])
photo("TurnOnMicrowave", [-0.7, 0.2, 1.6], [0.5, -0.1, 1.45], robot=False)
