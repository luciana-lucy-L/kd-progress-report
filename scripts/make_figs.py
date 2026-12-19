#!/usr/bin/env python3
"""Figures for the 3-week progress report (2026-11-28 .. 2026-12-19).

Every number below is copied from the project's records
(uav_kd_project/docs/50_records/50_log.md, docs/60_outputs/thesis_draft/*.md);
trajectories are read from results/deployment/*/S_state/pose.csv and
results/figures/*/report_data.json.

Run (conda env dbc241):  python scripts/make_figs.py
Writes assets/fig/en/*.png and assets/fig/zh/*.png.
"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJ = Path.home() / "uav_kd_project"
OUT = Path(__file__).resolve().parents[1] / "assets" / "fig"
sys.path.insert(0, str(PROJ))
from kd_uav.eval.perturb import apply as perturb  # noqa: E402

# ---- fixed colour per entity (never by rank) -------------------------------
C = dict(teacher="#3a3a3a", straight="#9a9a9a", traj="#257de0", ctrl="#f47230",
         jointT="#00b894", bc="#f2a600", joint="#ee7fac")
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

L = {
 "en": dict(
    teacher="Teacher (classical planner)", straight="Fly straight to goal (null)",
    student="Student", traj="TrajKD", ctrl="CtrlKD", jointT="JointKD · path head",
    joint="JointKD · velocity head", bc="BC", ctrl1="CtrlKD · first step only",
    legsr="Leg success rate", g1="G1 pass line (0.5 × teacher)",
    tch_line="Teacher", corridor="Unseen corridor map (test)",
    split_t="How large are the student's detours, relative to the teacher's?",
    latr="Detour size ratio (student / teacher)", train="Training maps",
    val="New map family\n(validation)", tst="Corridor, static\n(test)",
    tdy="Corridor, pedestrians\n(test)",
    seen="Seen site floorplan2: 6 new goal legs", start="Start",
    noshift="", fullsize="MobileNetV2-1.0\n2.58M params · 15.8 ms",
    mnv3="MobileNetV3-small\n1.10M params · 6.1 ms",
    shuf="ShuffleNetV2-0.5\n0.63M params · 7.6 ms",
    clean="Clean", noise="Gaussian noise", blur="Gaussian blur", dark="Darkened ×0.4",
    delta="Change in leg success rate vs clean (95% CI)",
    trap="First obstacle (decision point)", ctrl_clean="CtrlKD, clean",
    ctrl_blur="CtrlKD, blurred camera", traj_blur="TrajKD, blurred camera",
    seedmean="mean", seeddot="one seed",
    ),
 "zh": dict(
    teacher="教师（经典规划器）", straight="朝目标直飞（空模型）",
    student="学生", traj="TrajKD", ctrl="CtrlKD", jointT="JointKD · 路径头",
    joint="JointKD · 速度头", bc="BC", ctrl1="CtrlKD · 只用第 1 步",
    legsr="腿成功率", g1="G1 通过线（0.5 × 教师）",
    tch_line="教师", corridor="未见过的走廊地图（测试）",
    split_t="学生的绕障幅度相当于教师的多少？",
    latr="绕障幅度比（学生 / 教师）", train="训练地图",
    val="新地图族\n（验证）", tst="走廊·静态\n（测试）",
    tdy="走廊·有行人\n（测试）",
    seen="已见场地 floorplan2：6 段新目标任务", start="起点",
    noshift="", fullsize="MobileNetV2-1.0\n258 万参数 · 15.8 ms",
    mnv3="MobileNetV3-small\n110 万参数 · 6.1 ms",
    shuf="ShuffleNetV2-0.5\n63 万参数 · 7.6 ms",
    clean="干净", noise="高斯噪声", blur="高斯模糊", dark="变暗 ×0.4",
    delta="腿成功率相对干净的变化（95% CI）",
    trap="第一个障碍（决策点）", ctrl_clean="CtrlKD，干净",
    ctrl_blur="CtrlKD，相机模糊", traj_blur="TrajKD，相机模糊",
    seedmean="均值", seeddot="单个种子",
    ),
}


from matplotlib import font_manager  # noqa: E402
_CJK = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
if _CJK.exists():
    font_manager.fontManager.addfont(str(_CJK))
CJK_NAME = font_manager.FontProperties(fname=str(_CJK)).get_name() if _CJK.exists() else "DejaVu Sans"


def style(lang):
    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": ["DejaVu Sans"] if lang == "en" else [CJK_NAME, "DejaVu Sans"],
        "font.size": 10.5, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT2,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": GRID, "savefig.dpi": 160,
        "axes.unicode_minus": False,
    })


def save(fig, lang, name):
    fig.savefig(OUT / lang / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def occ_bg(ax, rd, alpha=1.0):
    o = rd["occ"]
    img = plt.imread(str(rd["_dir"] / o["png"]))
    ax.imshow(img, cmap="gray", extent=[o["x0"], o["x0"] + o["w"], o["y0"], o["y0"] + o["h"]],
              origin="upper", alpha=alpha, interpolation="nearest", zorder=0)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def load_rd(name):
    d = PROJ / "results" / "figures" / name
    rd = json.load(open(d / "report_data.json"))
    rd["_dir"] = d
    return rd


def pose_tracks(group):
    out = []
    for ep in sorted((PROJ / "results" / "deployment" / group).glob("ea_fp2_static__r??")):
        p = ep / "S_state" / "pose.csv"
        if p.exists():
            out.append(pd.read_csv(p)[["x", "y"]].values[::4])
    return out


# ---------------------------------------------------------------------------
def fig_g1(lang):
    t = L[lang]
    rd = load_rd("g1_diagnosis")
    # tracks on the corridor
    fig, ax = plt.subplots(figsize=(11, 2.6))
    occ_bg(ax, rd)
    for key, col, lab in [("teacher", C["teacher"], t["teacher"]),
                          ("straight", C["straight"], t["straight"]),
                          ("s0", C["traj"], t["student"])]:
        for i, tr in enumerate(rd["tracks"][key][:1]):
            xy = np.array(tr["xy"])
            ax.plot(xy[:, 0], xy[:, 1], color=col, lw=2, ls="--" if key == "straight" else "-",
                    label=lab, zorder=3)
    g = np.array([gg if isinstance(gg, list) else [gg["x"], gg["y"]] for gg in rd["goals"]])
    ax.scatter(g[:, 0], g[:, 1], marker="*", s=120, color=TEXT, zorder=4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=False)
    ax.set_title(t["corridor"], loc="left", fontsize=11)
    save(fig, lang, "g1_tracks")

    # bars
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    rows = [(t["teacher"], 0.917, C["teacher"]), (t["straight"], 0.167, C["straight"]),
            (t["student"], 0.153, C["traj"])]
    for i, (lab, v, col) in enumerate(rows):
        ax.barh(i, v, color=col, height=0.55)
        ax.text(v + 0.02, i, f"{v:.2f}", va="center", color=TEXT)
    ax.set_yticks(range(3)); ax.set_yticklabels([r[0] for r in rows]); ax.invert_yaxis()
    ax.set_xlim(0, 1.05); ax.set_xlabel(t["legsr"])
    save(fig, lang, "g1_bars")


def fig_split(lang):
    t = L[lang]
    rd = load_rd("g1_diagnosis")
    df = pd.DataFrame(rd["split"]).astype({"latR": float, "latR_lo": float, "latR_hi": float})
    m = df.groupby("split", sort=False)[["latR"]].mean()
    order = ["train", "val", "test_static", "test_dyn9"]
    labs = [t["train"], t["val"], t["tst"], t["tdy"]]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    vals = [m.loc[k, "latR"] for k in order]
    cols = [C["traj"]] + ["#9cc3f0"] * 3
    ax.bar(range(4), vals, color=cols, width=0.55)
    for i, k in enumerate(order):
        for _, r in df[df.split == k].iterrows():
            ax.plot(i, r.latR, "o", ms=4, color=TEXT2, zorder=3)
        ax.text(i, vals[i] + 0.04, f"{vals[i]:.2f}", ha="center", color=TEXT)
    ax.axhline(1.0, color=C["teacher"], lw=1, ls=":")
    ax.text(3.45, 1.0, t["tch_line"] + " = 1", va="bottom", ha="right", color=TEXT2, fontsize=9)
    ax.set_xticks(range(4)); ax.set_xticklabels(labs)
    ax.set_ylim(0, 1.15); ax.set_ylabel(t["latr"])
    save(fig, lang, "g1_split")


def fig_seen(lang):
    t = L[lang]
    rd = load_rd("r2_arms")
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.9))
    for ax, key, title in [(axs[0], "teacher", t["teacher"]), (axs[1], "straight", t["straight"]),
                           (axs[2], "traj", t["student"] + " (TrajKD)")]:
        occ_bg(ax, rd)
        for ln in rd["tasks"]:
            ax.plot([ln["start"][0], ln["goal"][0]], [ln["start"][1], ln["goal"][1]],
                    color="#c8c8c8", lw=0.8, ls=":", zorder=1)
        eps = [e for e in rd["arms"][key]["episodes"] if not e["glitch"]][:3]
        for e in eps:
            xy = np.array(e["track"])
            ax.plot(xy[:, 0], xy[:, 1], color=C[key], lw=1.4, alpha=0.8, zorder=3)
        for k, ln in enumerate(rd["tasks"]):
            ax.text(ln["goal"][0], ln["goal"][1], str(k + 1), ha="center", va="center", fontsize=8,
                    color="white", bbox=dict(boxstyle="circle,pad=0.2", fc=TEXT, ec="none"), zorder=5)
        ax.plot(0, 0, "s", color=TEXT, ms=6, zorder=5)
        ax.set_xlim(-11, 11); ax.set_ylim(-11, 11)
        ax.set_title(title, fontsize=10.5)
    save(fig, lang, "seen_tracks")

    fig, ax = plt.subplots(figsize=(5.4, 2.4))
    rows = [(t["teacher"], 0.556, C["teacher"]), (t["student"] + " (TrajKD)", 0.369, C["traj"]),
            (t["straight"], 0.0, C["straight"])]
    for i, (lab, v, col) in enumerate(rows):
        ax.barh(i, max(v, 0.004), color=col, height=0.55)
        ax.text(v + 0.015, i, f"{v:.2f}", va="center")
    ax.axvline(0.278, color=TEXT2, lw=1, ls="--")
    ax.text(0.278, 2.55, t["g1"], color=TEXT2, fontsize=8.5, ha="left")
    ax.set_yticks(range(3)); ax.set_yticklabels([r[0] for r in rows]); ax.invert_yaxis()
    ax.set_xlim(0, 0.7); ax.set_xlabel(t["legsr"])
    save(fig, lang, "seen_bars")


def dotplot(ax, rows, t, xmax=0.75):
    for i, (key, lab, seeds, mean) in enumerate(rows):
        col = C[key.replace("1", "")] if key != "ctrl1" else C["ctrl"]
        ax.plot([0, mean], [i, i], color=GRID, lw=6, solid_capstyle="round", zorder=1)
        ax.scatter(seeds, [i] * len(seeds), s=22, color=col, alpha=0.55, zorder=2,
                   edgecolor="white", linewidth=0.8)
        face = "white" if key == "ctrl1" else col
        ax.scatter([mean], [i], s=90, facecolor=face, edgecolor=col, linewidth=2, zorder=3)
        ax.text(mean, i - 0.36, f"{mean:.2f}", ha="center", fontsize=9, color=TEXT)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[1] for r in rows]); ax.invert_yaxis()
    ax.axvline(0.278, color=TEXT2, lw=1, ls="--")
    ax.axvline(0.556, color=C["teacher"], lw=1, ls=":")
    ax.set_xlim(-0.02, xmax); ax.set_xlabel(t["legsr"])


def fig_r2(lang):
    t = L[lang]
    rows = [("jointT", t["jointT"], [0.33, 0.46, 0.50], 0.43),
            ("traj", t["traj"], [0.67, 0.17, 0.44, 0.33, 0.33], 0.37),
            ("ctrl", t["ctrl"], [0.43, 0.33, 0.33], 0.37),
            ("ctrl1", t["ctrl1"], [0.38, 0.33], 0.35),
            ("bc", t["bc"], [0.13, 0.10, 0.33], 0.19),
            ("joint", t["joint"], [0.04, 0.07, 0.07], 0.06)]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    dotplot(ax, rows, t)
    ax.text(0.283, -0.75, t["g1"], color=TEXT2, fontsize=8.5)
    ax.text(0.561, -0.75, t["tch_line"] + " 0.56", color=TEXT2, fontsize=8.5)
    ax.set_ylim(len(rows) - 0.4, -1.0)
    save(fig, lang, "r2_dots")

    rd = load_rd("r2_arms")
    keys = ["teacher", "traj", "ctrl", "jointT", "joint", "bc"]
    fig, axs = plt.subplots(2, 3, figsize=(10.5, 7.4))
    for ax, key in zip(axs.flat, keys):
        occ_bg(ax, rd)
        eps = [e for e in rd["arms"][key]["episodes"] if not e["glitch"]]
        for e in eps:
            xy = np.array(e["track"])
            ax.plot(xy[:, 0], xy[:, 1], color=C[key], lw=1.0, alpha=0.45, zorder=3)
        for k, ln in enumerate(rd["tasks"]):
            ax.text(ln["goal"][0], ln["goal"][1], str(k + 1), ha="center", va="center", fontsize=7,
                    color="white", bbox=dict(boxstyle="circle,pad=0.2", fc=TEXT, ec="none"), zorder=5)
        ax.plot(0, 0, "s", color=TEXT, ms=5, zorder=5)
        ax.set_xlim(-11, 11); ax.set_ylim(-11, 11)
        ax.set_title(f"{t[key]}  (n={len(eps)})", fontsize=10)
    fig.tight_layout()
    save(fig, lang, "r2_tracks")


def fig_comp(lang):
    t = L[lang]
    data = [  # backbone label, traj seeds, traj mean, ctrl seeds, ctrl mean
        (t["fullsize"], [0.67, 0.17, 0.44, 0.33, 0.33, 0.67, 0.375], 0.435, [0.43, 0.33, 0.33], 0.367),
        (t["mnv3"], [0.33, 0.33, 0.57, 0.57], 0.450, [0.33, 0.33, 0.33, 0.33], 0.333),
        (t["shuf"], [0.0, 0.12, 0.23, 0.0], 0.088, [0.33, 0.07, 0.33, 0.33], 0.263),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    for i, (lab, ts, tm, cs, cm) in enumerate(data):
        for off, key, s, m in [(-0.17, "traj", ts, tm), (0.17, "ctrl", cs, cm)]:
            y = i + off
            ax.plot([0, m], [y, y], color=GRID, lw=5, solid_capstyle="round", zorder=1)
            ax.scatter(s, [y] * len(s), s=20, color=C[key], alpha=0.55, edgecolor="white", lw=0.8, zorder=2)
            ax.scatter([m], [y], s=80, color=C[key], zorder=3, label=t[key] if i == 0 else None)
            ax.text(m + 0.025, y, f"{m:.2f}", va="center", fontsize=9)
    ax.set_yticks(range(3)); ax.set_yticklabels([d[0] for d in data]); ax.invert_yaxis()
    ax.axvline(0.278, color=TEXT2, lw=1, ls="--")
    ax.text(0.283, -0.55, t["g1"], color=TEXT2, fontsize=8.5)
    ax.set_ylim(2.45, -0.7)
    ax.set_xlim(-0.02, 0.75); ax.set_xlabel(t["legsr"])
    ax.legend(loc="lower right", frameon=False)
    save(fig, lang, "comp_dots")


def fig_perturb_examples(lang):
    t = L[lang]
    a = np.load(PROJ / "data/processed/ds1/train__floorplan2-static__r01/rgb224.npy", mmap_mode="r")
    img = np.ascontiguousarray(a[51])
    rng = np.random.default_rng(0)
    specs = [("clean", t["clean"], ""), ("noise:2", t["noise"], "σ = 0.08"),
             ("blur:3", t["blur"], "σ = 4 px"), ("dark:2", t["dark"], "")]
    fig, axs = plt.subplots(1, 4, figsize=(11, 3.1))
    for ax, (sp, lab, par) in zip(axs, specs):
        ax.imshow(perturb(img, sp, rng=rng))
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(lab + (f"  ({par})" if par else ""), fontsize=10.5)
    save(fig, lang, "perturb_examples")


def fig_r3(lang):
    t = L[lang]
    # 4 seeds x 5 flights, full-size backbone; thesis draft table Z.1
    D = {
        "noise": {"bc": (-0.06, -0.29, 0.22), "ctrl": (-0.24, -0.34, -0.17),
                  "traj": (0.08, -0.16, 0.29), "jointT": (-0.15, -0.43, 0.08)},
        "blur": {"bc": (-0.01, -0.23, 0.25), "ctrl": (-0.34, -0.41, -0.28),
                 "traj": (0.12, -0.11, 0.33), "jointT": (0.12, -0.02, 0.25)},
        "dark": {"bc": (0.03, -0.20, 0.26), "ctrl": (-0.33, -0.40, -0.26),
                 "traj": (-0.01, -0.24, 0.21), "jointT": (0.16, 0.03, 0.28)},
    }
    order = ["ctrl", "traj", "jointT", "bc"]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.0), sharey=True)
    for ax, p in zip(axs, ["noise", "blur", "dark"]):
        ax.axvspan(-0.6, 0, color="#fbeee8", zorder=0)
        ax.axvline(0, color=TEXT2, lw=1)
        for i, k in enumerate(order):
            m, lo, hi = D[p][k]
            sig = lo > 0 or hi < 0
            ax.plot([lo, hi], [i, i], color=C[k], lw=2.2, solid_capstyle="round")
            ax.scatter([m], [i], s=70, facecolor=C[k] if sig else "white", edgecolor=C[k], lw=2, zorder=3)
            ax.text(hi + 0.03, i, f"{m:+.2f}", va="center", fontsize=9)
        ax.set_title(t[p], fontsize=10.5)
        ax.set_xlim(-0.6, 0.55)
        ax.set_yticks(range(4)); ax.set_yticklabels([t[k] for k in order])
    axs[0].invert_yaxis()
    fig.supxlabel(t["delta"], fontsize=10, color=TEXT2, y=-0.04)
    fig.tight_layout()
    save(fig, lang, "r3_delta")


def fig_trap(lang):
    t = L[lang]
    rd = load_rd("r2_arms")
    groups = [(t["ctrl_clean"], [f"r2_ea_ctrl_s{s}" for s in range(4)], C["ctrl"]),
              (t["ctrl_blur"], [f"r3_ea_ctrl_blur3_s{s}" for s in range(4)], C["ctrl"]),
              (t["traj_blur"], [f"r3_ea_traj_blur3_s{s}" for s in range(4)], C["traj"])]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.9))
    for ax, (title, gs, col) in zip(axs, groups):
        occ_bg(ax, rd)
        n = 0
        for g in gs:
            for xy in pose_tracks(g):
                ax.plot(xy[:, 0], xy[:, 1], color=col, lw=1.0, alpha=0.45, zorder=3)
                n += 1
        ax.add_patch(plt.Circle((-1.7, 1.8), 1.0, fc="none", ec="#ec4647", lw=2, zorder=4))
        ax.plot(0, 0, "s", color=TEXT, ms=5, zorder=5)
        ax.set_xlim(-11, 11); ax.set_ylim(-11, 11)
        ax.set_title(f"{title}  (n={n})", fontsize=10)
    axs[0].annotate(t["trap"], xy=(-2.6, 2.4), xytext=(-8.5, 8.6), fontsize=9, color="#ec4647",
                    arrowprops=dict(arrowstyle="->", color="#ec4647"))
    save(fig, lang, "r3_trap_tracks")


if __name__ == "__main__":
    for lang in ("en", "zh"):
        style(lang)
        for f in (fig_g1, fig_split, fig_seen, fig_r2, fig_comp, fig_perturb_examples, fig_r3, fig_trap):
            f(lang)
            print(lang, f.__name__, "ok")
