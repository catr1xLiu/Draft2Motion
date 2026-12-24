"""Figure rows for the pilot study, rendered from the replayed simulator states."""

import json, sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt, mujoco, numpy as np

W, H = 960, 800


def load(run):
    R = f"out/{run}"
    m = mujoco.MjModel.from_binary_path(f"{R}/model.mjb")
    m.vis.global_.offwidth = W
    m.vis.global_.offheight = H
    m.vis.quality.offsamples = 8
    return m, mujoco.MjData(m), np.load(f"{R}/qpos.npy"), np.array(json.load(open(f"{R}/marks.json"))["origin"])


def free(o, az, el, dist, look):
    c = mujoco.MjvCamera()
    c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.azimuth, c.elevation, c.distance = az, el, dist
    c.lookat[:] = o + np.array(look)
    return c


def shoot(m, d, r, q, cam, pts=()):
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [0, 1, 0, 0, 0, 0]
    opt.sitegroup[:] = 0
    r.update_scene(d, cam, opt)
    im = r.render().copy()
    g = [r.scene.camera[0], r.scene.camera[1]]
    p = (g[0].pos + g[1].pos) / 2
    f = np.array(g[0].forward)
    u = np.array(g[0].up)
    s = np.cross(f, u)
    foc = H / 2 * g[0].frustum_near / g[0].frustum_top
    uv = [[W / 2 + foc * ((x - p) @ s) / ((x - p) @ f), H / 2 - foc * ((x - p) @ u) / ((x - p) @ f)] for x in pts]
    return im, np.array(uv)


def row(panels, out):
    fig, ax = plt.subplots(1, len(panels), figsize=(3.5 * len(panels), 3.35))
    for i, (a, (im, cap, boxes)) in enumerate(zip(ax, panels)):
        a.imshow(im)
        a.set_xticks([])
        a.set_yticks([])
        a.set_xlim(0, W)
        a.set_ylim(H, 0)
        a.set_title(f"({'abcd'[i]}) {cap}", fontsize=9.5, loc="left")
        for uv, col, ls, lab, off in boxes:
            a.add_patch(plt.Polygon(uv, fill=False, ec=col, lw=2.2, ls=ls))
            a.text(
                uv[:, 0].mean() + off[0],
                uv[:, 1].min() + off[1],
                lab,
                color="white",
                fontsize=8,
                ha="center",
                va="bottom",
                weight="bold",
                bbox=dict(fc=col, ec="none", pad=1.6),
            )
    fig.tight_layout(pad=0.4, w_pad=0.6)
    fig.savefig(out + ".png", dpi=300)
    fig.savefig(out + ".pdf", dpi=300)
    plt.close(fig)


which = sys.argv[1]
out = sys.argv[2]
if which == "microwave":
    m, d, q, o = load("h3_mug_microwave")
    r = mujoco.Renderer(m, H, W)
    cam = free(o, 130, -28, 1.05, [0.07, 0.13, 0.09])
    win = o + np.array([[-0.001, 0.055, 0.055], [-0.001, 0.225, 0.055], [-0.001, 0.225, 0.16], [-0.001, 0.055, 0.16]])
    opn = o + np.array([[0.047, 0.269, 0.034], [0.254, 0.269, 0.034], [0.254, 0.269, 0.178], [0.047, 0.269, 0.178]])
    P = []
    for k, (s, cap) in enumerate(
        [
            (0, "Start: put the mug in the microwave"),
            (300, "Mug grasped and carried"),
            (345, "Pushed into the open door"),
            (684, "Second try fails, mug on its side"),
        ]
    ):
        im, uv = shoot(m, d, r, q[s], cam, np.vstack([win, opn]))
        P.append(
            (
                im,
                cap,
                [
                    (uv[:4], "#d62728", "--", "VLM's target", (-30, -14)),
                    (uv[4:], "#2ca02c", "-", "real opening", (60, -14)),
                ]
                if k == 0
                else [],
            )
        )
elif which == "bowl_on_plate":
    m, d, q, o = load("n1_bowl_plate_nominal")
    r = mujoco.Renderer(m, H, W)
    cam = free(o, 150, -25, 0.95, [0.12, 0.12, 0.08])
    P = [
        (shoot(m, d, r, q[s], cam)[0], c, [])
        for s, c in [
            (0, "Start: put the bowl on the plate"),
            (58, "Grasp the rim"),
            (115, "Carry to the plate"),
            (len(q) - 1, "Placed, task complete"),
        ]
    ]
elif which == "wine_rack":
    m, d, q, o = load("h1_wine_rack")
    r = mujoco.Renderer(m, H, W)
    cam = free(o, 150, -18, 1.15, [0.1, -0.08, 0.17])
    P = [
        (shoot(m, d, r, q[s], cam)[0], c, [])
        for s, c in [
            (0, "Start: put the bottle on the rack"),
            (295, "Descends onto the bottle"),
            (345, "Lifts with an empty gripper"),
            (len(q) - 1, "Releases nothing over the rack"),
        ]
    ]
else:
    m, d, q, o = load("h2_stack_bowls_tray")
    r = mujoco.Renderer(m, H, W)
    cam = free(o, 100, -22, 0.85, [0.17, -0.02, 0.1])
    P = [
        (shoot(m, d, r, q[s], cam)[0], c, [])
        for s, c in [
            (0, "Start: stack bowls, put in tray"),
            (185, "Bowls stacked"),
            (282, "Lift: only the top bowl comes up"),
            (len(q) - 1, "Recovers, at 1.9x the step budget"),
        ]
    ]
row(P, out)
