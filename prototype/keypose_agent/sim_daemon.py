"""Persistent LIBERO episode for a SOLVE-style keypose agent driven from the shell (the "VLM" is whoever calls agent.py).

One process holds one episode. agent.py sends one tool call per invocation over a Unix socket; the daemon executes it,
renders the observation the agent sees (overlay image + text state) and logs timing. Time spent inside the daemon
(stepping MuJoCo, rendering, drawing, video encoding) is "sim time"; the gaps between calls are "model time".

Run inside the LIBERO sim env (scripts/cloud_sim.sh):
    python prototype/keypose_agent/sim_daemon.py --suite libero_goal --task 5 --out runs/push_plate
"""

from __future__ import annotations

import argparse
import json
import os
import textwrap
import time
import traceback
from multiprocessing.connection import Listener

import cv2
import imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from robosuite.utils import camera_utils as CU

AGENT_CAM, WRIST_CAM = "agentview", "robot0_eye_in_hand"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

# Executor constants (robosuite OSC_POSE, delta mode: action 1.0 = 5 cm / 0.5 rad goal offset per 20 Hz step).
POS_TOL, ROT_TOL = 0.004, np.deg2rad(3.0)
MAX_STEPS_PER_KEYPOSE = 160
GRIPPER_STEPS = 15
MAX_KEYPOSES = 5

# LIBERO's official per-suite step budgets (vla-eval MAX_STEP_MAPPING).
BUDGET = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}

# RealSense D435-like sensor model. Depth RMS = Z^2 * subpixel / (f * B) (Intel BKM tuning paper), f ~ 447 px at
# 848 px width (~87 deg HFOV), B = 50 mm; Z-accuracy within +-2% (D400 datasheet). Calibration errors are per-episode.
F_REAL, BASELINE, W_REAL = 447.0, 0.050, 848
NOISE = {
    "none": dict(
        subpix=0.0,
        scale_sd=0.0,
        scale_max=0.0,
        dropout=0.0,
        t_sd=0.0,
        r_sd_deg=0.0,
        f_sd=0.0,
        c_sd=0.0,
        artifacts=False,
    ),
    "nominal": dict(
        subpix=0.08,
        scale_sd=0.007,
        scale_max=0.02,
        dropout=0.005,
        t_sd=0.003,
        r_sd_deg=0.4,
        f_sd=0.003,
        c_sd=1.0,
        artifacts=True,
    ),
    "pessimistic": dict(
        subpix=0.15,
        scale_sd=0.015,
        scale_max=0.03,
        dropout=0.02,
        t_sd=0.008,
        r_sd_deg=1.0,
        f_sd=0.01,
        c_sd=3.0,
        artifacts=True,
    ),
}


# ----------------------------------------------------------------------------------------------------------------------
# Orientation: 4D [pointing_x, pointing_y, pointing_z, rotate_wrist]
# ----------------------------------------------------------------------------------------------------------------------


def _unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def closing_reference(z):
    """Wrist=0 closing axis: task +Y projected onto the plane normal to the pointing direction (task +X if degenerate)."""
    for ref in (np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])):
        c = ref - ref.dot(z) * z
        if np.linalg.norm(c) > 0.15:
            return _unit(c)
    raise ValueError("degenerate pointing vector")


def pointing_wrist_to_R(point, wrist_deg):
    """Gripper frame columns: x = finger closing axis, y = z cross x, z = pointing (approach) direction."""
    z = _unit(point)
    c0 = closing_reference(z)
    th = np.deg2rad(wrist_deg)
    x = c0 * np.cos(th) + np.cross(z, c0) * np.sin(th)
    return np.stack([x, np.cross(z, x), z], axis=1)


def R_to_pointing_wrist(R):
    z = R[:, 2]
    c0 = closing_reference(z)
    x = R[:, 0]
    ang = np.degrees(np.arctan2(np.cross(c0, x).dot(z), c0.dot(x)))
    ang = (ang + 90.0) % 180.0 - 90.0  # parallel gripper is symmetric under 180 deg about its pointing axis
    return z, ang


def rot_err_axis_angle(R_target, R_cur):
    """World-frame axis-angle of R_target @ R_cur.T, with the 180-deg finger symmetry taken into account."""
    best = None
    for flip in (np.eye(3), np.diag([-1.0, -1.0, 1.0])):
        Re = (R_target @ flip) @ R_cur.T
        aa = cv2.Rodrigues(Re)[0].ravel()
        if best is None or np.linalg.norm(aa) < np.linalg.norm(best):
            best = aa
    return best


# ----------------------------------------------------------------------------------------------------------------------
# Episode
# ----------------------------------------------------------------------------------------------------------------------


class Episode:
    def __init__(self, suite, task_id, init_idx, out, res, wrist_res, max_steps, overlay="full", noise="none", seed=0):
        self.out = out
        self.noise_level = noise
        self.nz = NOISE[noise]
        self.rng = np.random.default_rng(seed)
        self.overlay = overlay  # "full" or "none" (ablation: pixel rulers + query marks only)
        os.makedirs(out, exist_ok=True)
        s = benchmark.get_benchmark_dict()[suite]()
        task = s.get_task(task_id)
        self.instruction = task.language
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        self.res, self.wres = res, wrist_res
        self.env = OffScreenRenderEnv(
            bddl_file_name=bddl,
            camera_names=[AGENT_CAM, WRIST_CAM],
            camera_heights=[res, wrist_res],
            camera_widths=[res, wrist_res],
            camera_depths=[True, False],
        )
        self.env.seed(0)
        self.env.reset()
        self.obs = self.env.set_init_state(s.get_task_init_states(task_id)[init_idx])
        self.sim = self.env.env.sim
        self.site = self.sim.model.site_name2id("gripper0_grip_site")
        self.max_steps = max_steps
        self.steps = 0
        self.success = False
        self.grip_cmd = -1.0
        self.last_call = "(none yet)"
        self.queries = []  # [(label, pixel, task_xyz)]
        self.n_calls = {"observe": 0, "move_eef": 0, "query_points": 0, "wait": 0}
        self.n_keyposes = 0

        # Writers: raw agentview, depth (colourized), overlay + last tool call.
        self.writers = {
            k: imageio.get_writer(os.path.join(out, f"{k}.mp4"), fps=20, quality=7, macro_block_size=8)
            for k in ("raw", "depth", "overlay")
        }
        self.font = ImageFont.truetype(FONT, 13)
        self.font_lbl = ImageFont.truetype(FONT_B, max(11, res // 40))

        # Settle (LIBERO convention: a few no-op steps so objects come to rest).
        for _ in range(10):
            self._step(np.r_[np.zeros(6), -1.0], record=False)
        self.calibrate()
        self.record_frame()

    # -------------------------------------------------------------- sensing ----------------------------------------
    def images(self, true_depth=False):
        rgb = self.obs[f"{AGENT_CAM}_image"][::-1].copy()  # robosuite renders bottom-up; flip to upright
        depth = CU.get_real_depth_map(self.sim, self.obs[f"{AGENT_CAM}_depth"])[::-1, :, 0].astype(np.float64)
        wrist = self.obs[f"{WRIST_CAM}_image"][::-1].copy()
        if not true_depth and hasattr(self, "depth_scale"):
            depth = self.corrupt_depth(depth)
        return rgb, depth, wrist

    def depth_sigma(self, Z):
        """Per-pixel depth noise (m) of the modelled stereo camera at range Z (m)."""
        return Z**2 * self.nz["subpix"] / (F_REAL * BASELINE)

    def corrupt_depth(self, Z):
        """Stereo-depth artefacts: per-episode scale bias, spatially correlated noise, stereo occlusion shadows left of
        near objects, flying pixels at depth edges, random dropout. Invalid pixels read 0, as on a RealSense."""
        nz = self.nz
        if nz["subpix"] == 0 and not nz["artifacts"]:
            return Z
        Zt = Z
        Z = Z * self.depth_scale
        n = cv2.GaussianBlur(self.rng.standard_normal(Z.shape), (0, 0), 1.5)
        Z = Z + self.depth_sigma(Z) * n / n.std()
        if nz["artifacts"]:
            lo = cv2.erode(Zt, np.ones((3, 3)))
            hi = cv2.dilate(Zt, np.ones((3, 3)))
            edge = (hi - lo) > 0.03
            a = self.rng.uniform(0, 1, Z.shape)
            Z = np.where(edge, (lo + a * (hi - lo)) * self.depth_scale, Z)
            disp = self.K_true[0, 0] * BASELINE / Zt
            shadow = np.zeros(Z.shape, bool)
            for k in range(1, 12):
                shadow[:, :-k] |= (disp[:, k:] - disp[:, :-k]) > k
            drop = self.rng.uniform(0, 1, Z.shape) < nz["dropout"]
            Z = np.where(shadow | drop, 0.0, Z)
        return Z

    def tcp(self):
        return self.sim.data.site_xpos[self.site].copy(), self.sim.data.site_xmat[self.site].reshape(3, 3).copy()

    def gripper_width(self):
        q = self.obs["robot0_gripper_qpos"]
        return float(q[0] - q[1])

    # -------------------------------------------------------------- calibration ------------------------------------
    def calibrate(self):
        """Camera: intrinsics + mounting (extrinsics) are known, as for a depth camera bolted to a known pose.
        Table: pose recovered with solvePnP from a square fiducial lying on the table, then cross-checked against a
        RANSAC plane fit on the depth image. In simulation the marker is virtual: its corner pixels are the
        projection of a 10 cm square placed on the table, with 0.5 px Gaussian detection noise."""
        self.K_true = CU.get_camera_intrinsic_matrix(self.sim, AGENT_CAM, self.res, self.res)
        E = CU.get_camera_extrinsic_matrix(self.sim, AGENT_CAM)  # camera->world, OpenCV axes (x right, y down)
        self.R_true, self.t_true = E[:3, :3].copy(), E[:3, 3].copy()
        # Believed calibration = truth + per-episode calibration error (intrinsics, hand-eye extrinsics, depth scale).
        nz, rng = self.nz, self.rng
        K = self.K_true.copy()
        K[0, 0] *= 1 + rng.normal(0, nz["f_sd"])
        K[1, 1] *= 1 + rng.normal(0, nz["f_sd"])
        K[0, 2] += rng.normal(0, nz["c_sd"] * self.res / W_REAL)
        K[1, 2] += rng.normal(0, nz["c_sd"] * self.res / W_REAL)
        self.K = K
        dR = cv2.Rodrigues(rng.normal(0, np.deg2rad(nz["r_sd_deg"]), 3))[0]
        self.R_wc = self.R_true @ dR
        self.t_wc = self.t_true + rng.normal(0, nz["t_sd"], 3)
        self.depth_scale = 1 + float(np.clip(rng.normal(0, nz["scale_sd"]), -nz["scale_max"], nz["scale_max"]))
        self.grid_tol = max(0.008, 3 * self.depth_sigma(1.3) + 1.3 * abs(self.depth_scale - 1) + 0.005)
        base = self.sim.data.body_xpos[self.sim.model.body_name2id("robot0_base")].copy()
        self.base_world = base

        # --- virtual fiducial + solvePnP ---
        table_z_true = self.true_table_top()  # used ONLY to place the virtual marker (and to report the error)
        c = np.array([0.05, 0.10, table_z_true])
        half = 0.05
        corners_m = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]], float)
        corners_w = corners_m + c
        px = self.project(corners_w, true_cam=True) + rng.normal(0, 0.5, (4, 2))  # where the marker really appears
        ok, rvec, tvec = cv2.solvePnP(corners_m, px, self.K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        R_cm = cv2.Rodrigues(rvec)[0]
        R_wm = self.R_wc @ R_cm
        t_wm = self.R_wc @ tvec.ravel() + self.t_wc
        n_pnp = R_wm[:, 2] * np.sign(R_wm[2, 2])
        z_pnp = t_wm[2]

        # --- depth RANSAC plane check ---
        _, depth, _ = self.images()
        pts = self.backproject_grid(depth, stride=4)
        best_in, best = 0, None
        for _ in range(200):
            s = pts[rng.choice(len(pts), 3, replace=False)]
            n = np.cross(s[1] - s[0], s[2] - s[0])
            if np.linalg.norm(n) < 1e-9:
                continue
            n = _unit(n)
            d = -n.dot(s[0])
            inl = np.abs(pts @ n + d) < max(0.003, 2 * self.depth_sigma(1.3))
            if inl.sum() > best_in:
                best_in, best = inl.sum(), (n, d)
        n_d, d_d = best
        if n_d[2] < 0:
            n_d, d_d = -n_d, -d_d
        z_depth = -d_d / n_d[2]  # plane height at x=y=0 (near-horizontal plane)

        self.table_n, self.table_z = n_pnp, z_pnp
        # Task frame: robot-base axes, origin on the table plane under the image centre, rounded to 5 cm.
        ray = self.R_wc @ np.linalg.inv(self.K) @ np.array([self.res / 2, self.res / 2, 1.0])
        lam = (z_pnp - self.t_wc[2]) / ray[2]
        hit = self.t_wc + lam * ray
        self.origin = np.array([round(hit[0] / 0.05) * 0.05, round(hit[1] / 0.05) * 0.05, z_pnp])
        self.calib = {
            "camera_mount_world": self.t_wc.round(4).tolist(),
            "pnp_table_height_world": round(float(z_pnp), 4),
            "pnp_table_normal": n_pnp.round(4).tolist(),
            "depth_ransac_table_height_world": round(float(z_depth), 4),
            "depth_ransac_normal": n_d.round(4).tolist(),
            "depth_ransac_inlier_frac": round(best_in / len(pts), 3),
            "true_table_height_world": table_z_true,
            "noise_level": self.noise_level,
            "depth_scale_error_pct": round(100 * (self.depth_scale - 1), 2),
            "extrinsic_err_mm": round(1000 * float(np.linalg.norm(self.t_wc - self.t_true)), 1),
            "extrinsic_err_deg": round(
                float(np.degrees(np.linalg.norm(cv2.Rodrigues(self.R_true.T @ self.R_wc)[0]))), 2
            ),
            "focal_err_pct": round(100 * (self.K[0, 0] / self.K_true[0, 0] - 1), 2),
            "query_error_mm": self.measure_query_error(),
            "task_origin_world": self.origin.round(4).tolist(),
            "robot_base_in_task": (self.base_world - self.origin).round(3).tolist(),
        }
        json.dump(self.calib, open(os.path.join(self.out, "calibration.json"), "w"), indent=1)

    def true_table_top(self):
        m = self.sim.model
        best = None
        for g in range(m.ngeom):
            n = m.geom_id2name(g) or ""
            if "table" in n and m.geom_type[g] == 6:
                top = self.sim.data.geom_xpos[g][2] + m.geom_size[g][2]
                area = m.geom_size[g][0] * m.geom_size[g][1]
                if best is None or area > best[0]:
                    best = (area, float(top))
        if best is not None:
            return best[1]
        # No box named "table" (e.g. living-room scenes use a mesh): dominant horizontal surface in true depth.
        _, dt, _ = self.images(true_depth=True)
        vv, uu = np.mgrid[0 : self.res : 4, 0 : self.res : 4]
        z = dt[vv, uu].ravel()
        rays = np.c_[uu.ravel(), vv.ravel(), np.ones(z.size)] @ np.linalg.inv(self.K_true).T
        P = (rays * z[:, None]) @ self.R_true.T + self.t_true
        h = P[:, 2][(P[:, 2] > 0.3) & (P[:, 2] < self.t_true[2] - 0.2)]
        cnt, edges = np.histogram(h, bins=np.arange(h.min(), h.max() + 0.005, 0.005))
        i = int(np.argmax(cnt))
        return float(np.median(h[(h >= edges[i]) & (h < edges[i + 1])]))

    def project(self, Pw, true_cam=False):
        Pw = np.atleast_2d(Pw)
        R, t, K = (self.R_true, self.t_true, self.K_true) if true_cam else (self.R_wc, self.t_wc, self.K)
        Xc = (Pw - t) @ R
        uv = Xc @ K.T
        return uv[:, :2] / uv[:, 2:3]

    def query_world(self, uv, depth, R=None, t=None, K=None, patch=2):
        """Pixel -> world point: median of the valid depth in a (2*patch+1)^2 window. None if too few valid pixels."""
        R = self.R_wc if R is None else R
        t = self.t_wc if t is None else t
        K = self.K if K is None else K
        u, v = int(round(uv[0])), int(round(uv[1]))
        if not (0 <= u < self.res and 0 <= v < self.res):
            return None, 0
        w = depth[max(0, v - patch) : v + patch + 1, max(0, u - patch) : u + patch + 1]
        valid = w[w > 0]
        if len(valid) < min(5, w.size):
            return None, len(valid)
        z = float(np.median(valid))
        ray = np.linalg.inv(K) @ np.array([uv[0], uv[1], 1.0])
        return R @ (ray * z) + t, len(valid)

    def measure_query_error(self, n=400):
        """3D error of query_points vs ground truth on random scene pixels (table + objects, robot excluded)."""
        _, dn, _ = self.images()
        _, dt, _ = self.images(true_depth=True)
        errs, vecs = [], []
        tries = 0
        while len(errs) < n and tries < 20 * n:
            tries += 1
            uv = self.rng.uniform(8, self.res - 8, 2)
            Pt, _ = self.query_world(uv, dt, self.R_true, self.t_true, self.K_true, patch=0)
            if Pt is None or Pt[2] > self.t_true[2] - 0.3 or np.linalg.norm(Pt[:2] - self.base_world[:2]) < 0.25:
                continue
            Pn, _ = self.query_world(uv, dn)
            if Pn is None:
                continue
            errs.append(np.linalg.norm(Pn - Pt))
            vecs.append(Pn - Pt)
        e = 1000 * np.array(errs)
        v = 1000 * np.array(vecs)
        return {
            "n": len(e),
            "median": round(float(np.median(e)), 1),
            "p90": round(float(np.percentile(e, 90)), 1),
            "max": round(float(e.max()), 1),
            "mean_bias_xyz": v.mean(0).round(1).tolist(),
        }

    def cam_depth(self, Pw):
        return ((np.atleast_2d(Pw) - self.t_wc) @ self.R_wc)[:, 2]

    def backproject(self, uv, depth):
        uv = np.atleast_2d(np.asarray(uv, float))
        u = np.clip(np.round(uv[:, 0]).astype(int), 0, self.res - 1)
        v = np.clip(np.round(uv[:, 1]).astype(int), 0, self.res - 1)
        z = depth[v, u]
        rays = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(self.K).T
        return (rays * z[:, None]) @ self.R_wc.T + self.t_wc

    def backproject_grid(self, depth, stride=4):
        vv, uu = np.mgrid[0 : self.res : stride, 0 : self.res : stride]
        uv = np.c_[uu.ravel(), vv.ravel()].astype(float)
        P = self.backproject(uv, depth)
        return P[P[:, 2] < self.t_wc[2] - 0.05]

    def to_task(self, Pw):
        return np.asarray(Pw) - self.origin

    def to_world(self, Pt):
        return np.asarray(Pt, float) + self.origin

    # -------------------------------------------------------------- drawing ----------------------------------------
    def draw_overlay(self, rgb, depth, scale=1):
        """Frame triad at the task origin, 10 cm grid on the table (hidden where objects occlude it), TCP marker with
        a drop line to the table and its height, gripper axes, pixel rulers on the border, and queried points."""
        img = rgb.copy()
        res = self.res
        z0 = self.table_z
        ox, oy = self.origin[0], self.origin[1]

        def visible(P, tol=None):
            tol = self.grid_tol if tol is None else tol
            uv = self.project(P)
            inb = (uv[:, 0] >= 0) & (uv[:, 0] < res) & (uv[:, 1] >= 0) & (uv[:, 1] < res)
            vis = np.zeros(len(P), bool)
            idx = np.where(inb)[0]
            # never draw on the robot's pedestal (within 15 cm of the base in xy)
            near_base = np.linalg.norm(P[:, :2] - self.base_world[:2], axis=1) < 0.15
            inb &= ~near_base
            idx = np.where(inb)[0]
            if len(idx):
                u = uv[idx, 0].astype(int)
                v = uv[idx, 1].astype(int)
                vis[idx] = np.abs(depth[v, u] - self.cam_depth(P[idx])) < tol  # on the visible table surface
            return uv, vis

        if self.overlay == "none":
            return self.draw_minimal(img)

        # Grid: lines every 10 cm from -0.5..0.5 m around the origin; only where the table surface is visible.
        grid = np.zeros_like(img)
        gmask = np.zeros(img.shape[:2], np.uint8)
        span = np.arange(-0.5, 0.501, 0.1)
        fine = np.linspace(-0.5, 0.5, 400)
        lines = [(np.c_[np.full_like(fine, ox + a), oy + fine, np.full_like(fine, z0)], "x", a) for a in span]
        lines += [(np.c_[ox + fine, np.full_like(fine, oy + a), np.full_like(fine, z0)], "y", a) for a in span]
        for P, kind, a in lines:
            uv, vis = visible(P)
            # Also require the point to actually lie on the table (depth surface close to the plane).
            seg = uv.astype(np.int32)
            for i in range(len(P) - 1):
                if vis[i] and vis[i + 1]:
                    cv2.line(gmask, tuple(seg[i]), tuple(seg[i + 1]), 255, 1, cv2.LINE_AA)
        img = np.where(gmask[..., None] > 0, (0.45 * img + 0.55 * 255).astype(np.uint8), img)

        pil = Image.fromarray(img)
        d = ImageDraw.Draw(pil)
        f = self.font_lbl

        def text(xy, s, fill):
            d.text(xy, s, font=f, fill=fill, stroke_width=2, stroke_fill=(0, 0, 0))

        # Grid labels: where each line is visible, label at its first visible point nearest the image border.
        for P, kind, a in lines:
            if abs(a) < 1e-9:
                continue
            uv, vis = visible(P)
            idx = np.where(vis)[0]
            if len(idx) == 0:
                continue
            i = idx[-1]  # x lines: label at the right end; y lines: at the near (camera-side) end
            u, v = uv[i]
            lab = f"x={a:+.1f}" if kind == "x" else f"y={a:+.1f}"
            u = min(max(u, 2), res - 8 * len(lab) - 2)
            v = min(max(v, 2), res - 16)
            text((u + 2, v - 14 if kind == "x" else v + 2), lab, (255, 255, 160))

        # Axis triad at origin (10 cm each), drawn on top.
        O = self.origin
        cols = {"X": (255, 60, 60), "Y": (60, 230, 60), "Z": (80, 140, 255)}
        o_uv = self.project(O)[0]
        for k, e in zip("XYZ", np.eye(3)):
            tip = self.project(O + 0.1 * e)[0]
            d.line([tuple(o_uv), tuple(tip)], fill=cols[k], width=4)
            dirv = _unit(tip - o_uv)
            for s in (-1, 1):
                wing = tip - 9 * dirv + 5 * s * np.array([-dirv[1], dirv[0]])
                d.line([tuple(tip), tuple(wing)], fill=cols[k], width=3)
            text(tuple(tip + 6 * dirv - [6, 8]), "+" + k, cols[k])
        d.ellipse([o_uv[0] - 4, o_uv[1] - 4, o_uv[0] + 4, o_uv[1] + 4], fill=(255, 255, 255))
        text((o_uv[0] + 6, o_uv[1] + 4), "0", (255, 255, 255))

        # TCP: marker, drop line to table, height label, pointing arrow (blue) and closing axis (yellow).
        p, R = self.tcp()
        tcp_uv = self.project(p)[0]
        foot = np.array([p[0], p[1], z0])
        foot_uv = self.project(foot)[0]
        d.line([tuple(tcp_uv), tuple(foot_uv)], fill=(255, 0, 255), width=2)
        d.ellipse([foot_uv[0] - 5, foot_uv[1] - 3, foot_uv[0] + 5, foot_uv[1] + 3], outline=(255, 0, 255), width=2)
        ap = self.project(p + 0.06 * R[:, 2])[0]
        d.line([tuple(tcp_uv), tuple(ap)], fill=(0, 200, 255), width=3)
        for s in (-1, 1):
            cl = self.project(p + s * 0.04 * R[:, 0])[0]
            d.line([tuple(tcp_uv), tuple(cl)], fill=(255, 220, 0), width=3)
        d.ellipse([tcp_uv[0] - 6, tcp_uv[1] - 6, tcp_uv[0] + 6, tcp_uv[1] + 6], outline=(255, 0, 255), width=3)
        pt = self.to_task(p)
        text((tcp_uv[0] + 9, tcp_uv[1] - 22), f"TCP z={pt[2]:.2f}", (255, 120, 255))

        # Queried points.
        for lab, uv, xyz in self.queries[-12:]:
            u, v = uv
            d.line([(u - 6, v), (u + 6, v)], fill=(0, 255, 255), width=2)
            d.line([(u, v - 6), (u, v + 6)], fill=(0, 255, 255), width=2)
            text((u + 5, v + 3), lab, (0, 255, 255))

        # Pixel rulers (for query_points): ticks every 32 px, labels every 64 px.
        for t in range(0, res, 32):
            L = 8 if t % 64 == 0 else 4
            d.line([(t, 0), (t, L)], fill=(255, 255, 255), width=1)
            d.line([(0, t), (L, t)], fill=(255, 255, 255), width=1)
            if t % 64 == 0 and t > 0:
                d.text((t - 9, L), str(t), font=self.font, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
                d.text(
                    (L + 1, t - 7), str(t), font=self.font, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0)
                )
        return np.asarray(pil)

    def draw_minimal(self, img):
        """Ablation view: no frame, grid or TCP marks; only pixel rulers and queried points."""
        pil = Image.fromarray(img)
        d = ImageDraw.Draw(pil)
        for lab, (u, v), xyz in self.queries[-12:]:
            d.line([(u - 6, v), (u + 6, v)], fill=(0, 255, 255), width=2)
            d.line([(u, v - 6), (u, v + 6)], fill=(0, 255, 255), width=2)
            d.text((u + 5, v + 3), lab, font=self.font_lbl, fill=(0, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        for t in range(0, self.res, 32):
            L = 8 if t % 64 == 0 else 4
            d.line([(t, 0), (t, L)], fill=(255, 255, 255), width=1)
            d.line([(0, t), (L, t)], fill=(255, 255, 255), width=1)
            if t % 64 == 0 and t > 0:
                d.text((t - 9, L), str(t), font=self.font, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
                d.text(
                    (L + 1, t - 7), str(t), font=self.font, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0)
                )
        return np.asarray(pil)

    def annotate_wrist(self, img):
        """Mark the fingertip centre (TCP) and the finger closing axis in the wrist view."""
        K = CU.get_camera_intrinsic_matrix(self.sim, WRIST_CAM, self.res, self.res)
        E = CU.get_camera_extrinsic_matrix(self.sim, WRIST_CAM)
        p, R = self.tcp()

        def proj(P):
            Xc = (np.atleast_2d(P) - E[:3, 3]) @ E[:3, :3]
            uv = Xc @ K.T
            return uv[:, :2] / uv[:, 2:3]

        pil = Image.fromarray(img)
        d = ImageDraw.Draw(pil)
        c = proj(p)[0]
        a, b = proj(p + 0.03 * R[:, 0])[0], proj(p - 0.03 * R[:, 0])[0]
        d.line([tuple(a), tuple(b)], fill=(255, 220, 0), width=3)
        d.ellipse([c[0] - 7, c[1] - 7, c[0] + 7, c[1] + 7], outline=(255, 0, 255), width=3)
        d.text(
            (8, 6),
            "wrist cam | magenta: TCP (fingertip centre) | yellow: finger closing axis",
            font=self.font,
            fill=(255, 255, 255),
            stroke_width=2,
            stroke_fill=(0, 0, 0),
        )
        return np.asarray(pil)

    def depth_vis(self, depth):
        near, far = 0.6, 2.0
        x = np.clip((depth - near) / (far - near), 0, 1)
        img = cv2.applyColorMap((255 * (1 - x)).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1].copy()
        img[depth <= 0] = 0  # invalid depth
        return img

    def text_panel(self, width, s, lines=7):
        pil = Image.new("RGB", (width, 16 * lines + 8), (20, 20, 20))
        d = ImageDraw.Draw(pil)
        wrapped = []
        for para in s.split("\n"):
            wrapped += textwrap.wrap(para, width=max(20, width // 8)) or [""]
        if len(wrapped) > lines:
            wrapped = wrapped[: lines - 1] + ["..."]
        for i, ln in enumerate(wrapped):
            d.text((6, 4 + 16 * i), ln, font=self.font, fill=(220, 220, 220))
        return np.asarray(pil)

    def record_frame(self):
        rgb, depth, _ = self.images()
        ov = self.draw_overlay(rgb, depth)
        self.writers["raw"].append_data(rgb)
        self.writers["depth"].append_data(self.depth_vis(depth))
        self.writers["overlay"].append_data(
            np.vstack([ov, self.text_panel(self.res, "last tool call: " + self.last_call)])
        )

    # -------------------------------------------------------------- acting -----------------------------------------
    def _step(self, action, record=True):
        self.obs, r, done, info = self.env.step(action)
        self.steps += 1
        if done:
            self.success = True
        if record:
            self.record_frame()

    def go_to(self, p_target, R_target, max_steps=MAX_STEPS_PER_KEYPOSE, speed=1.0):
        hist = []
        for i in range(max_steps):
            p, R = self.tcp()
            dp = p_target - p
            dr = rot_err_axis_angle(R_target, R)
            if np.linalg.norm(dp) < POS_TOL and np.linalg.norm(dr) < ROT_TOL:
                return i, dp, dr
            hist.append((p, R))
            if i >= 20:  # stalled: <1.5 mm and <1 deg of progress over the last 15 steps -> blocked by contact
                p_old, R_old = hist[-15]
                if np.linalg.norm(p - p_old) < 0.0015 and np.linalg.norm(cv2.Rodrigues(R @ R_old.T)[0]) < np.deg2rad(1):
                    self.stalled = True
                    return i, dp, dr
            a_pos = dp / 0.05 * 1.5
            n = np.linalg.norm(a_pos)
            cap = 0.6 * speed
            if n > cap:
                a_pos *= cap / n
            a_rot = dr / 0.5 * 1.2
            n = np.linalg.norm(a_rot)
            if n > 0.5:
                a_rot *= 0.5 / n
            self._step(np.r_[a_pos, a_rot, self.grip_cmd])
            if self.success:
                return i + 1, dp, dr
        p, R = self.tcp()
        return max_steps, p_target - p, rot_err_axis_angle(R_target, R)

    def actuate(self, g):
        self.grip_cmd = 1.0 if g == "close" else -1.0
        p, R = self.tcp()
        for _ in range(GRIPPER_STEPS):
            dp = p - self.tcp()[0]
            self._step(np.r_[np.clip(dp / 0.05 * 1.5, -0.3, 0.3), np.zeros(3), self.grip_cmd])
            if self.success:
                return

    # -------------------------------------------------------------- tools ------------------------------------------
    def state_text(self):
        p, R = self.tcp()
        pt = self.to_task(p)
        z, w = R_to_pointing_wrist(R)
        return (
            f"TCP pos (task frame, m): [{pt[0]:+.3f}, {pt[1]:+.3f}, {pt[2]:+.3f}]\n"
            f"TCP pointing: [{z[0]:+.2f}, {z[1]:+.2f}, {z[2]:+.2f}], rotate_wrist: {w:+.0f} deg\n"
            f"gripper: commanded {'close' if self.grip_cmd > 0 else 'open'}, finger opening {1000 * self.gripper_width():.0f} mm (max ~80)\n"
            f"env steps used: {self.steps} / {self.max_steps}; task success: {self.success}"
        )

    def observe(self, tag):
        rgb, depth, wrist = self.images()
        ov = self.draw_overlay(rgb, depth)
        wr = cv2.resize(wrist, (self.res, self.res), interpolation=cv2.INTER_CUBIC)
        if self.overlay == "full":
            wr = self.annotate_wrist(wr)
        both = np.hstack([ov, np.full((self.res, 6, 3), 255, np.uint8), wr])
        path = os.path.join(self.out, "obs", f"{tag}.png")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        Image.fromarray(both).save(path)
        # Separate files for the report.
        Image.fromarray(rgb).save(path.replace(".png", "_raw.png"))
        Image.fromarray(self.depth_vis(depth)).save(path.replace(".png", "_depth.png"))
        return path

    def tool_move_eef(self, args):
        kps = args["keyposes"]
        if not 1 <= len(kps) <= MAX_KEYPOSES:
            return {"error": f"1..{MAX_KEYPOSES} keyposes per call"}
        self.queries = []  # query marks refer to the old scene
        fb = []
        for i, kp in enumerate(kps):
            p, R = self.tcp()
            pt = self.to_task(p)
            z_cur, w_cur = R_to_pointing_wrist(R)
            pos = pt.copy()  # dimensions left out (or null) hold their current value
            for j, v in enumerate(kp.get("pos") or []):
                if v is not None:
                    pos[j] = float(v)
            point = kp.get("point", z_cur)
            wrist = kp.get("wrist", w_cur)
            R_t = pointing_wrist_to_R(point, wrist)
            self.stalled = False
            n, dp, dr = self.go_to(self.to_world(pos), R_t, speed=float(kp.get("speed", 1.0)))
            self.n_keyposes += 1
            rec = {
                "keypose": i,
                "steps": n,
                "pos_err_mm": round(1000 * float(np.linalg.norm(dp)), 1),
                "rot_err_deg": round(float(np.degrees(np.linalg.norm(dr))), 1),
            }
            if self.stalled:
                rec["warning"] = "stopped short: motion stalled (blocked by contact?)"
            elif n >= MAX_STEPS_PER_KEYPOSE:
                rec["warning"] = "did not converge within the step cap"
            if "gripper" in kp and not self.success:
                self.actuate(kp["gripper"])
                w = self.gripper_width()
                rec["gripper"] = kp["gripper"]
                rec["finger_opening_mm"] = round(1000 * w, 1)
                if kp["gripper"] == "close" and w < 0.004:
                    rec["grasp"] = "closed fully: likely EMPTY grasp"
            fb.append(rec)
            if self.success:
                break
        return {"feedback": fb}

    def tool_query_points(self, args):
        _, depth, _ = self.images()
        _, dtrue, _ = self.images(true_depth=True)
        out = []
        gt = open(os.path.join(self.out, "queries_gt.jsonl"), "a")  # analysis only; never shown to the agent
        for j, uv in enumerate(args["pixels"]):
            P, nvalid = self.query_world(uv, depth)
            lab = f"q{len(self.queries)}"
            if P is None:
                out.append(
                    {
                        "label": lab,
                        "pixel": uv,
                        "xyz_task": None,
                        "source": f"invalid depth (only {nvalid}/25 valid pixels in the 5x5 patch)",
                    }
                )
                continue
            t = self.to_task(P)
            self.queries.append((lab, tuple(map(float, uv)), t))
            src = "depth camera, median of 5x5 patch"
            if self.noise_level != "none":
                Z = float(((P - self.t_wc) @ self.R_wc)[2])
                src += (
                    f"; per-pixel depth noise ~{1000 * self.depth_sigma(Z):.0f} mm at {Z:.2f} m, plus calibration error"
                )
            out.append({"label": lab, "pixel": uv, "xyz_task": [round(float(v), 3) for v in t], "source": src})
            Pt, _ = self.query_world(uv, dtrue, self.R_true, self.t_true, self.K_true, patch=0)
            if Pt is not None:
                gt.write(
                    json.dumps(
                        {
                            "label": lab,
                            "pixel": uv,
                            "err_mm": round(1000 * float(np.linalg.norm(P - Pt)), 1),
                            "err_vec_mm": (1000 * (P - Pt)).round(1).tolist(),
                        }
                    )
                    + "\n"
                )
        gt.close()
        return {"points": out}

    def tool_wait(self, args):
        for _ in range(int(args.get("steps", 10))):
            self._step(np.r_[np.zeros(6), self.grip_cmd])
        return {"waited": int(args.get("steps", 10))}

    def close(self):
        for w in self.writers.values():
            w.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--task", type=int, required=True)
    ap.add_argument("--init", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--wrist-res", type=int, default=256)
    ap.add_argument("--max-steps", type=int, default=None, help="step budget; default: LIBERO's per-suite budget")
    ap.add_argument("--overlay", choices=["full", "none"], default="full")
    ap.add_argument("--noise", choices=list(NOISE), default="none")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    budget = a.max_steps or BUDGET.get(a.suite, 400)

    ep = Episode(a.suite, a.task, a.init, a.out, a.res, a.wrist_res, budget, a.overlay, a.noise, a.seed)
    sock = os.path.join(a.out, "agent.sock")
    if os.path.exists(sock):
        os.remove(sock)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    timing = {"t_first_call": None, "t_last_reply": None, "sim_busy_s": 0.0, "calls": 0}
    print(f"ready: {ep.instruction}", flush=True)

    with Listener(sock, family="AF_UNIX") as L:
        while True:
            conn = L.accept()
            msg = conn.recv()
            t0 = time.time()
            if timing["t_first_call"] is None:
                timing["t_first_call"] = t0
            tool, args = msg["tool"], msg.get("args", {})
            reply = {}
            try:
                if tool != "observe" and tool != "end":
                    ep.last_call = json.dumps({"tool": tool, **args})
                if tool == "observe":
                    reply = {}
                elif tool == "move_eef":
                    reply = ep.tool_move_eef(args)
                elif tool == "query_points":
                    reply = ep.tool_query_points(args)
                elif tool == "wait":
                    reply = ep.tool_wait(args)
                elif tool == "end":
                    reply = {"ended": args.get("reason", "")}
                else:
                    reply = {"error": f"unknown tool {tool}"}
                if tool in ep.n_calls:
                    ep.n_calls[tool] += 1
                timing["calls"] += 1
                if tool != "end":
                    tag = f"{timing['calls']:03d}_{tool}"
                    reply["image"] = ep.observe(tag)
                    reply["state"] = ep.state_text()
                    ep.record_frame()
            except Exception as ex:
                reply = {"error": repr(ex), "trace": traceback.format_exc()[-1500:]}
            t1 = time.time()
            timing["sim_busy_s"] += t1 - t0
            timing["t_last_reply"] = t1
            log.write(
                json.dumps(
                    {
                        "t_recv": t0,
                        "t_reply": t1,
                        "tool": tool,
                        "args": args,
                        "reply": {k: v for k, v in reply.items() if k != "trace"},
                        "steps": ep.steps,
                        "success": ep.success,
                    }
                )
                + "\n"
            )
            log.flush()
            if ep.steps >= 2 * ep.max_steps and not ep.success:
                reply["ended"] = "hard stop at 2x the step budget"
            if ep.success or tool == "end" or "ended" in reply:
                total = t1 - timing["t_first_call"]
                summary = {
                    "instruction": ep.instruction,
                    "success": ep.success,
                    "success_within_budget": bool(ep.success and ep.steps <= ep.max_steps),
                    "step_budget": ep.max_steps,
                    "env_steps": ep.steps,
                    "calls": ep.n_calls,
                    "keyposes": ep.n_keyposes,
                    "wall_total_s": round(total, 1),
                    "sim_busy_s": round(timing["sim_busy_s"], 1),
                    "model_time_s": round(total - timing["sim_busy_s"], 1),
                    "calibration": ep.calib,
                }
                reply["episode_summary"] = summary
                json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
                conn.send(reply)
                conn.close()
                break
            conn.send(reply)
            conn.close()
    ep.close()


if __name__ == "__main__":
    main()
