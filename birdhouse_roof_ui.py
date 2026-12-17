"""
birdhouse_roof_ui.py  -  window (ttkbootstrap) for the birdhouse roof calculator.

SETUP
    * Put this file in the SAME folder as birdhouse_roof.py (e.g. D:\\python) and run it:
          python birdhouse_roof_ui.py
    * Needs:  pip install ttkbootstrap numpy scipy matplotlib

USE
    * Change any input on the left; the results on the right update by themselves
      (untick "Auto-update" and press Calculate if you prefer to do it by hand).
    * Your inputs are remembered between sessions in inputs/birdhouse_inputs.json (not tracked by git).
      The first time, the window starts from the example inputs in Dummy_data/birdhouse_inputs.json.
    * All maths lives in birdhouse_roof.py; this file only shows it.
    * "Print templates (PDF)" writes the notched disc and the six roof faces at true size (1:1).
    * Generated files are saved in the output/ folder beside this file (created if needed).
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
import sys
import tkinter as tk
from tkinter import filedialog, messagebox

import numpy as np
import ttkbootstrap as ttk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import birdhouse_roof as eng  # noqa: E402  (the calculation engine)

INPUTS_DIR = os.path.join(HERE, "inputs")                       # your own measurements (not tracked by git)
DUMMY_FILE = os.path.join(HERE, "Dummy_data", "birdhouse_inputs.json")   # example inputs (tracked)
SAVE_FILE = os.path.join(INPUTS_DIR, "birdhouse_inputs.json")    # last-used inputs, saved on close
COLORS = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#b07aa1", "#76b7b2"]

FIX_LABELS = {
    "Closing hexagon with my sides (default)": "closing",
    "Closing, every angle the same direction": "closure",
    "Side lengths + towards 120°": "blend",
    "Side lengths only": "side",
    "Towards 120° only": "regular",
    "Equal share": "equal",
}
FIX_DEFAULT = "Closing hexagon with my sides (default)"

OVERHANG_MODES = {
    "horizontal: mm on the ground": "horizontal",
    "vertical: mm the beams overlap the walls": "vertical",
}
OVERHANG_DEFAULT = "horizontal: mm on the ground"

DEFAULTS = {
    **{f"side{i}": str(v) for i, v in enumerate(eng.SIDES)},
    **{f"angle{i}": str(v) for i, v in enumerate(eng.ANGLES)},
    "bungalow_height": str(eng.BUNGALOW_HEIGHT),
    "beam_side": str(eng.BEAM_SIDE),
    "overhang": str(eng.OVERHANG),
    "overhang_mode": next((k for k, v in OVERHANG_MODES.items() if v == eng.OVERHANG_MODE), OVERHANG_DEFAULT),
    "apex_mode": "centroid",
    "apex_x": "75.0", "apex_y": "130.0",
    "apex_ca": "0", "apex_da": "150.0", "apex_cb": "3", "apex_db": "150.0",
    "drive": eng.DRIVE, "value": str(eng.VALUE), "ref": str(eng.REF),
    "disc_height": str(eng.DISC_HEIGHT),
    "dowel_d": str(eng.DOWEL_DIAMETER), "notch_leg": str(eng.DISC_NOTCH_LEG),
    "slat_width": str(eng.SLAT_WIDTH), "slat_overlap": str(eng.OVERLAP_ROOFING_TILES),
    "tile_thickness": str(eng.ROOFING_TILE_THICKNESS), "stacking": eng.TILE_STACKING,
    "slat_top": str(eng.SLAT_TOP_BELOW_APEX),
    "face_cut_on": eng.FACE_CUT_HEIGHT is not None,
    "face_cut_h": str(eng.FACE_CUT_HEIGHT if eng.FACE_CUT_HEIGHT is not None else 100.0),
    "face_offset": str(eng.FACE_TEMPLATE_OFFSET),
    "sig_len": str(eng.SIGMA_LEN_MM), "sig_ang": str(eng.SIGMA_ANG_DEG),
    "fix_method": FIX_DEFAULT,
    "auto": True,
}
BOOL_KEYS = {"auto", "face_cut_on"}





class InputError(ValueError):
    def __init__(self, key, msg):
        super().__init__(msg)
        self.key = key


# ------------------------------- small widgets -------------------------------
class Scrollable(ttk.Frame):
    """A vertically scrolling frame (plain ttk, works with every ttkbootstrap version)."""

    def __init__(self, parent, width=400):
        super().__init__(parent)
        bg = ttk.Style().lookup("TFrame", "background") or "#ffffff"
        self.canvas = tk.Canvas(self, highlightthickness=0, width=width, bg=bg)
        self.vsb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas)
        self.inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self.win, width=e.width))
        self.canvas.configure(yscrollcommand=self.vsb.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.vsb.pack(side="right", fill="y")
        self.canvas.bind("<Enter>", lambda e: self.canvas.bind_all("<MouseWheel>", self._wheel))
        self.canvas.bind("<Leave>", lambda e: self.canvas.unbind_all("<MouseWheel>"))

    def _wheel(self, e):
        self.canvas.yview_scroll(int(-1 * (e.delta / 120)) if e.delta else 0, "units")


def make_table(parent, cols, height=8):
    """cols = [(key, heading, width), ...] -> (frame, treeview)"""
    frame = ttk.Frame(parent)
    tv = ttk.Treeview(frame, columns=[c[0] for c in cols], show="headings", height=height,
                      bootstyle="primary")
    for key, head, w in cols:
        tv.heading(key, text=head)
        tv.column(key, width=w, anchor="center", stretch=True)
    vsb = ttk.Scrollbar(frame, orient="vertical", command=tv.yview)
    tv.configure(yscrollcommand=vsb.set)
    tv.pack(side="left", fill="both", expand=True)
    vsb.pack(side="right", fill="y")
    return frame, tv


def fill(tv, rows, tags=None):
    tv.delete(*tv.get_children())
    for k, r in enumerate(rows):
        tv.insert("", "end", values=r, tags=((tags[k],) if tags else ()))


def f2(x, d=2):
    if abs(x) < 0.5 * 10 ** (-d):
        x = 0.0                                              # no "-0.00"
    return f"{x:.{d}f}"


# ------------------------------- the model plot ------------------------------
def draw_model(fig, res, disc_h, view=None):
    roof, surf, slats = res["roof"], res["surf"], res["slats"]
    spine, ridge = res["spine"], res["ridge"]
    n = roof.n
    fig.clf()
    ax = fig.add_subplot(1, 2, 1, projection="3d")

    for i in range(n):
        tri = [surf.eave[i], surf.eave[(i + 1) % n], surf.top[i]]
        ax.add_collection3d(Poly3DCollection([tri], facecolor=COLORS[i % 6], alpha=0.30, edgecolor="none"))
    for i in range(n):
        zs = sorted({r["height_from"] for r in slats if r["face"] == i} |
                    {r["height_to"] for r in slats if r["face"] == i})
        for z in zs:
            a, b = surf.edge_at(i, z)
            ax.plot(*zip(a, b), color="saddlebrown", lw=0.8)
    e = np.vstack([surf.eave, surf.eave[:1]])
    ax.plot(e[:, 0], e[:, 1], e[:, 2], "k-", lw=2)
    mb = np.vstack([roof.P_base, roof.P_base[:1]])
    ax.plot(mb[:, 0], mb[:, 1], np.zeros(len(mb)), color="green", lw=1.5)
    for j in range(n):
        ax.plot(*zip(surf.eave[j], surf.top[j]), color="firebrick", lw=2.2)
        ax.plot(*zip(roof.P3[j], roof.A), color="grey", lw=1, ls=":")
        ax.text(*(roof.P_base[j].tolist() + [0.03 * roof.H]), f"P{j}", fontsize=10, weight="bold")
    ax.plot([roof.axy[0]] * 2, [roof.axy[1]] * 2, [-0.25 * roof.H, roof.H], "k:", lw=1.5)
    if spine is not None:
        for Q, col in ((spine, "navy"), (ridge, "royalblue")):
            q = np.vstack([Q, Q[:1]])
            ax.plot(q[:, 0], q[:, 1], [disc_h] * len(q), color=col, lw=2, ls="--")
    pts = np.vstack([surf.eave, surf.top, roof.P3, roof.A, [roof.axy[0], roof.axy[1], -0.25 * roof.H]])
    ax.set_xlim(pts[:, 0].min(), pts[:, 0].max())
    ax.set_ylim(pts[:, 1].min(), pts[:, 1].max())
    ax.set_zlim(pts[:, 2].min(), pts[:, 2].max())
    ax.set_box_aspect(np.ptp(pts, axis=0))
    ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]"); ax.set_zlabel("z [mm]")
    ax.set_title("Roof surface (drag to rotate)", fontsize=10)
    if view:
        ax.view_init(elev=view[0], azim=view[1])

    ax2 = fig.add_subplot(1, 2, 2)
    cen = roof.P_base.mean(axis=0)
    ep = np.vstack([surf.eave[:, :2], surf.eave[:1, :2]])
    ax2.fill(ep[:, 0], ep[:, 1], color="burlywood", alpha=0.35)
    ax2.plot(ep[:, 0], ep[:, 1], "k-", lw=2, label="lowest edge of the roof")
    bb = np.vstack([roof.P_base, roof.P_base[:1]])
    ax2.plot(bb[:, 0], bb[:, 1], "g-", lw=1.5, label="measured hexagon")
    if spine is not None:
        for Q, col, lab in ((spine, "navy", "disc, inner"), (ridge, "royalblue", "disc, outer")):
            q = np.vstack([Q, Q[:1]])
            ax2.plot(q[:, 0], q[:, 1], color=col, lw=1.5, ls="--", label=lab)
    for j in range(n):
        ax2.plot(*zip(roof.axy, surf.eave[j][:2]), color="firebrick", lw=1, ls="--")
        out = roof.P_base[j] - cen
        out = out / np.linalg.norm(out)
        shift = np.linalg.norm(surf.eave[j][:2] - roof.P_base[j])
        ax2.annotate(f"P{j}\n{roof.fit_angles[j]:.1f}°", roof.P_base[j] + out * (0.45 * shift + 0.12 * surf.eave_len.mean()),
                     ha="center", va="center", fontsize=8, weight="bold")
        mid = 0.5 * (surf.eave[j][:2] + surf.eave[(j + 1) % n][:2])
        ev = surf.eave[(j + 1) % n][:2] - surf.eave[j][:2]
        nu = np.array([ev[1], -ev[0]]) / np.linalg.norm(ev)
        ax2.annotate(f"side {j}\n{surf.eave_len[j]:.1f}", mid + nu * 0.17 * surf.eave_len.mean(),
                     ha="center", va="center", fontsize=7, color="navy")
    ax2.plot(*roof.axy, "ro", ms=7, label="central beam")
    ax2.set_aspect("equal")
    ax2.grid(alpha=0.3)
    ax2.set_xlabel("x [mm]"); ax2.set_ylabel("y [mm]")
    ax2.set_title("Plan view (from above)", fontsize=10)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=7)
    ax2.margins(0.15)
    fig.subplots_adjust(left=0.01, right=0.985, bottom=0.14, top=0.93, wspace=0.12)


# ------------------------------------ app ------------------------------------
class App(ttk.Window):
    def __init__(self):
        super().__init__(title="Birdhouse roof calculator", themename="flatly", size=(1600, 940))
        self.minsize(1100, 700)
        self.v = {}
        self.entries = {}
        self._after_id = None
        self._loading = True
        self.res = None
        self.inp = None
        self.slat_rows_all = []

        self._build_left()
        self._build_right()
        self._build_status()
        self._load_last()
        self._sanitize()
        self._loading = False
        self.update_states()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(150, self.calculate)

    # ----- variables / fields -------------------------------------------------
    def var(self, key):
        v = tk.BooleanVar(value=DEFAULTS[key]) if key in BOOL_KEYS else tk.StringVar(value=DEFAULTS[key])
        v.trace_add("write", lambda *a: self._changed())
        self.v[key] = v
        return v

    def field(self, parent, row, label, key, unit="", width=9, col=0):
        ttk.Label(parent, text=label).grid(row=row, column=col, sticky="w", padx=(0, 6), pady=2)
        e = ttk.Entry(parent, textvariable=self.var(key), width=width)
        e.grid(row=row, column=col + 1, sticky="we", pady=2)
        if unit:
            ttk.Label(parent, text=unit).grid(row=row, column=col + 2, sticky="w", padx=(4, 0))
        self.entries[key] = e
        return e

    def section(self, title):
        lf = ttk.Labelframe(self.panel, text=title, padding=8)
        lf.pack(fill="x", padx=8, pady=5)
        return lf

    # ----- left panel: inputs ---------------------------------------------------
    def _build_left(self):
        self.body = ttk.Frame(self)
        self.body.pack(fill="both", expand=True)
        left = ttk.Frame(self.body)
        left.pack(side="left", fill="y")

        bar = ttk.Frame(left, padding=(8, 8, 8, 2))
        bar.pack(fill="x")
        ttk.Button(bar, text="Calculate", bootstyle="primary", command=self.calculate).grid(row=0, column=0, padx=2)
        ttk.Button(bar, text="Reset", bootstyle="secondary-outline", command=self.reset).grid(row=0, column=1, padx=2)
        ttk.Button(bar, text="Save inputs…", bootstyle="secondary-outline", command=self.save_inputs).grid(row=0, column=2, padx=2)
        ttk.Button(bar, text="Load inputs…", bootstyle="secondary-outline", command=self.load_inputs).grid(row=0, column=3, padx=2)
        bar2 = ttk.Frame(left, padding=(8, 2, 8, 4))
        bar2.pack(fill="x")
        ttk.Checkbutton(bar2, text="Auto-update", variable=self.var("auto"), bootstyle="round-toggle").grid(row=0, column=0, padx=2)
        ttk.Button(bar2, text="Export CSV…", bootstyle="info-outline", command=self.export_csv).grid(row=0, column=1, padx=(10, 2))
        ttk.Button(bar2, text="Print templates (PDF)…", bootstyle="success", command=self.export_templates).grid(row=0, column=2, padx=2)

        sc = Scrollable(left, width=400)
        sc.pack(fill="both", expand=True)
        self.panel = sc.inner

        # 1. hexagon
        lf = self.section("1  Hexagon on top of the bungalow sticks")
        for c, t in enumerate(("Corner", "Side to next [mm]", "Angle at corner [°]")):
            ttk.Label(lf, text=t, bootstyle="secondary").grid(row=0, column=c, padx=3, pady=(0, 3))
        for i in range(6):
            ttk.Label(lf, text=f"{i}").grid(row=i + 1, column=0)
            e1 = ttk.Entry(lf, textvariable=self.var(f"side{i}"), width=10)
            e1.grid(row=i + 1, column=1, padx=3, pady=1)
            e2 = ttk.Entry(lf, textvariable=self.var(f"angle{i}"), width=10)
            e2.grid(row=i + 1, column=2, padx=3, pady=1)
            self.entries[f"side{i}"], self.entries[f"angle{i}"] = e1, e2
        self.angle_sum = ttk.Label(lf, text="", bootstyle="secondary", wraplength=360)
        self.angle_sum.grid(row=7, column=0, columnspan=3, sticky="w", pady=(4, 0))
        ttk.Label(lf, text="Corners go counter-clockwise seen from above; side i runs from corner i to i+1.",
                  wraplength=360, bootstyle="secondary").grid(row=8, column=0, columnspan=3, sticky="w")
        ttk.Label(lf, text="Divide the missing / surplus degrees (720° minus the sum) by:").grid(
            row=9, column=0, columnspan=3, sticky="w", pady=(8, 0))
        ttk.Combobox(lf, textvariable=self.var("fix_method"), values=list(FIX_LABELS), state="readonly",
                     width=40).grid(row=10, column=0, columnspan=3, sticky="we", pady=2)
        fb = ttk.Frame(lf)
        fb.grid(row=11, column=0, columnspan=3, sticky="w", pady=2)
        ttk.Button(fb, text="Fix angle sum", bootstyle="warning", command=self.fix_angles).pack(side="left")
        ttk.Button(fb, text="Undo", bootstyle="secondary-outline", command=self.undo_angles).pack(side="left", padx=6)
        ttk.Label(lf, text=("Closing hexagon: the net change is exactly 720° minus the sum, spread so that the hexagon with "
                            "your sides closes; some angles go up, some down. The other choices only share the difference "
                            "in one direction."),
                  wraplength=360, bootstyle="secondary").grid(row=12, column=0, columnspan=3, sticky="w")
        lf.columnconfigure(1, weight=1)
        lf.columnconfigure(2, weight=1)

        # 2. sizes
        lf = self.section("2  Heights, beam and overhang")
        self.field(lf, 0, "Bungalow height (bottom to roof start)", "bungalow_height", "mm")
        self.field(lf, 1, "Hip beam side (square section)", "beam_side", "mm")
        ttk.Label(lf, text="Overhang is given as").grid(row=2, column=0, sticky="w", pady=2)
        ttk.Combobox(lf, textvariable=self.var("overhang_mode"), values=list(OVERHANG_MODES), state="readonly",
                     width=36).grid(row=3, column=0, columnspan=3, sticky="we", pady=2)
        self.overhang_label = ttk.Label(lf, text="")
        self.overhang_label.grid(row=4, column=0, sticky="w", pady=2)
        e = ttk.Entry(lf, textvariable=self.var("overhang"), width=9)
        e.grid(row=4, column=1, sticky="we", pady=2)
        self.entries["overhang"] = e
        ttk.Label(lf, text="mm").grid(row=4, column=2, sticky="w", padx=(4, 0))
        ttk.Label(lf, wraplength=360, bootstyle="secondary", text=(
            "The beams rest with their tip on the top corner of the wall and run on downwards past it; the top of the "
            "roof does not move. The other overhang number is calculated.")).grid(row=5, column=0, columnspan=3, sticky="w")
        lf.columnconfigure(1, weight=1)

        # 3. apex
        lf = self.section("3  Position of the central beam (seen from above)")
        self.var("apex_mode")
        for r, (txt, val) in enumerate((("Centre of the hexagon", "centroid"), ("Coordinates x, y", "manual"),
                                        ("Distances from two corners", "corners"))):
            ttk.Radiobutton(lf, text=txt, value=val, variable=self.v["apex_mode"]).grid(row=r * 2, column=0, columnspan=4, sticky="w")
        sub = ttk.Frame(lf)
        sub.grid(row=1, column=0, columnspan=4, sticky="w", padx=22)
        self.field(sub, 0, "x", "apex_x", "mm", width=7)
        self.field(sub, 0, "y", "apex_y", "mm", width=7, col=3)
        sub2 = ttk.Frame(lf)
        sub2.grid(row=5, column=0, columnspan=4, sticky="w", padx=22)
        self.field(sub2, 0, "corner", "apex_ca", "", width=4)
        self.field(sub2, 0, "dist.", "apex_da", "mm", width=7, col=3)
        self.field(sub2, 1, "corner", "apex_cb", "", width=4)
        self.field(sub2, 1, "dist.", "apex_db", "mm", width=7, col=3)
        ttk.Label(lf, text="Corner 0 = origin, corner 1 on the +x axis.", bootstyle="secondary").grid(
            row=6, column=0, columnspan=4, sticky="w")

        # 4. roof shape
        lf = self.section("4  Roof shape (you pick one, the rest follows)")
        ttk.Label(lf, text="You choose").grid(row=0, column=0, sticky="w", pady=2)
        cbd = ttk.Combobox(lf, textvariable=self.var("drive"), values=["height", "dihedral", "pitch"],
                           state="readonly", width=10)
        cbd.grid(row=0, column=1, sticky="w")
        self.value_label = ttk.Label(lf, text="")
        self.value_label.grid(row=1, column=0, sticky="w", pady=2)
        e = ttk.Entry(lf, textvariable=self.var("value"), width=9)
        e.grid(row=1, column=1, sticky="w")
        self.entries["value"] = e
        self.value_unit = ttk.Label(lf, text="")
        self.value_unit.grid(row=1, column=2, sticky="w", padx=4)
        ttk.Label(lf, text="Reference hip / face").grid(row=2, column=0, sticky="w", pady=2)
        self.ref_box = ttk.Combobox(lf, textvariable=self.var("ref"), values=["mean", "0", "1", "2", "3", "4", "5"],
                                    state="readonly", width=10)
        self.ref_box.grid(row=2, column=1, sticky="w")
        ttk.Label(lf, text="Irregular roofs have a different angle on every hip / face: choose one or the mean.",
                  wraplength=360, bootstyle="secondary").grid(row=3, column=0, columnspan=3, sticky="w", pady=(3, 0))

        # 5. disc
        lf = self.section("5  Notched disc on the central beam")
        self.field(lf, 0, "Height above roof start", "disc_height", "mm")
        self.field(lf, 1, "Dowel diameter (hole in the disc)", "dowel_d", "mm")
        self.field(lf, 2, "Each side of the 90° incuts", "notch_leg", "mm")

        # 6. roofing tiles
        lf = self.section("6  Roofing tiles")
        self.field(lf, 0, "Width along the slope", "slat_width", "mm")
        self.field(lf, 1, "Overlap of the roofing tiles", "slat_overlap", "mm")
        self.field(lf, 2, "Tile thickness", "tile_thickness", "mm")
        ttk.Label(lf, text="Tiles stack as").grid(row=3, column=0, sticky="w", pady=2)
        ttk.Combobox(lf, textvariable=self.var("stacking"), values=["shingle", "cumulative", "flat"],
                     state="readonly", width=11).grid(row=3, column=1, sticky="w")
        self.field(lf, 4, "Stop this far below the top", "slat_top", "mm")
        ttk.Label(lf, wraplength=360, bootstyle="secondary", text=(
            "shingle: bottom tile flat, every other tile rests with its lower edge on the tile below.  "
            "cumulative: every course sits one thickness higher than the course below.  "
            "flat: no stacking.")).grid(row=5, column=0, columnspan=3, sticky="w", pady=(3, 0))
        lf.columnconfigure(1, weight=1)

        # 7. cardboard templates
        lf = self.section("7  Cardboard face templates")
        ttk.Checkbutton(lf, text="Cut the faces off at a height", variable=self.var("face_cut_on")).grid(
            row=0, column=0, columnspan=3, sticky="w")
        self.field(lf, 1, "Height above roof start", "face_cut_h", "mm")
        self.field(lf, 2, "Template surface above the beams", "face_offset", "mm")
        ttk.Label(lf, wraplength=360, bootstyle="secondary", text=(
            "Unticked: full triangles up to the top of the roof. Surface 0 = the beams themselves; "
            "e.g. 4 = underside of a flat tile, 8 = its visible surface.")).grid(row=3, column=0, columnspan=3, sticky="w")
        lf.columnconfigure(1, weight=1)

        # 8. tolerances
        lf = self.section("8  Measurement tolerance (for the best-fit hexagon)")
        self.field(lf, 0, "Length uncertainty", "sig_len", "mm")
        self.field(lf, 1, "Angle uncertainty", "sig_ang", "°")
        ttk.Label(self.panel, text="").pack(pady=12)

    # ----- right panel: results -------------------------------------------------
    def _build_right(self):
        right = ttk.Frame(self.body)
        right.pack(side="left", fill="both", expand=True, padx=(0, 6), pady=6)
        self.nb = ttk.Notebook(right)
        self.nb.pack(fill="both", expand=True)

        def tab(title):
            f = ttk.Frame(self.nb, padding=6)
            self.nb.add(f, text=title)
            return f

        # model
        t = tab("3D and plan view")
        self.fig = Figure(figsize=(10, 6), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=t)
        tb = NavigationToolbar2Tk(self.canvas, t, pack_toolbar=False)
        tb.update()
        tb.pack(side="bottom", fill="x")
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        # house view
        t = tab("House view")
        top = ttk.Frame(t)
        top.pack(fill="x", pady=(0, 4))
        ttk.Label(top, text="Right picture").pack(side="left")
        self.house_detail = tk.StringVar(value="Cross-section through a side")
        cbd2 = ttk.Combobox(top, textvariable=self.house_detail, state="readonly", width=30,
                            values=["Cross-section through a side", "Hip beam on the wall corner"])
        cbd2.pack(side="left", padx=6)
        cbd2.bind("<<ComboboxSelected>>", lambda e: self._draw_house())
        ttk.Label(top, text="number").pack(side="left")
        self.house_side = tk.StringVar(value="0")
        cbh = ttk.Combobox(top, textvariable=self.house_side, values=[str(i) for i in range(6)], state="readonly", width=4)
        cbh.pack(side="left", padx=6)
        cbh.bind("<<ComboboxSelected>>", lambda e: self._draw_house())
        ttk.Label(top, bootstyle="secondary", text=(
            "Left: the roof on the bungalow (drag to rotate).")).pack(side="left", padx=12)
        self.fig_house = Figure(figsize=(11, 5.6), dpi=100)
        self.canvas_house = FigureCanvasTkAgg(self.fig_house, master=t)
        tbh = NavigationToolbar2Tk(self.canvas_house, t, pack_toolbar=False)
        tbh.update()
        tbh.pack(side="bottom", fill="x")
        self.canvas_house.get_tk_widget().pack(fill="both", expand=True)

        # summary
        t = tab("Summary")
        fr, self.tv_sum = make_table(t, [("q", "Quantity", 430), ("v", "Value", 180), ("u", "Unit", 80)], height=30)
        self.tv_sum.column("q", anchor="w")
        self.tv_sum.column("v", anchor="e")
        self.tv_sum.tag_configure("h", background="#dfe7ee", font=("Segoe UI", 10, "bold"))
        fr.pack(fill="both", expand=True)

        # measurements
        t = tab("Hexagon")
        ttk.Label(t, text="Measured vs best-fit hexagon", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        fr, self.tv_fit = make_table(t, [("c", "Corner", 60), ("sm", "Side measured", 110), ("sf", "Side fitted", 110),
                                         ("sd", "Diff [mm]", 90), ("am", "Angle measured", 120),
                                         ("af", "Angle fitted", 110), ("ad", "Diff [°]", 90)], height=6)
        fr.pack(fill="x")
        self.fit_note = ttk.Label(t, text="", wraplength=900)
        self.fit_note.pack(anchor="w", pady=4)
        ttk.Label(t, text="Corner coordinates (mm, corner 0 = origin, corner 1 on +x)", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(10, 0))
        fr, self.tv_xy = make_table(t, [("c", "Corner", 60), ("bx", "Wall corner x", 100), ("by", "Wall corner y", 100),
                                        ("ex", "Roof edge x", 100), ("ey", "Roof edge y", 100),
                                        ("ez", "Roof edge height", 120)], height=6)
        fr.pack(fill="x")

        # beams
        t = tab("Hip beams")
        cols = [("h", "Hip", 40), ("len", "Length", 70), ("el", "Elevation", 70), ("seat", "Seat cut", 70),
                ("dih", "Dihedral", 70), ("tilt", "Cut tilt", 65), ("pk", "Ridge rise", 75),
                ("D", "Diagonal D", 85), ("tc", "Tip-cut dist.", 90), ("ts", "Beam end shift", 100),
                ("rs", "Edge shift", 80), ("ex", "Below wall top", 100), ("az", "Azimuth", 70)]
        fr, self.tv_beam = make_table(t, cols, height=7)
        fr.pack(fill="x")
        ttk.Label(t, justify="left", wraplength=1000, bootstyle="secondary", text=(
            "Length: along the beam from its lowest end (below the top of the walls) up to disc height, level cuts.   "
            "Elevation: beam angle to the horizontal.   Seat cut: end cut away from square for a level cut at the lower end "
            "(use the elevation angle instead for a vertical cut).   "
            "Cut tilt: slope of each cut plane against the horizontal diagonal of the square section.   "
            "Ridge rise: how far the ridge stands above that diagonal.   "
            "Diagonal D: remaining height of the beam section after cutting.   "
            "Tip-cut dist.: perpendicular distance from the beam's bottom tip to a cut plane.   "
            "Beam end / Edge shift: plan-view distance of the bottom-tip line / the top edge of the beam at its lower end "
            "from the wall corner, along the corner diagonal (+ = outside).   "
            "Below wall top: the part of the beam that hangs below the top of the wall, measured along the beam.   "
            "All lengths in mm, angles in degrees.")).pack(anchor="w", pady=6)

        # faces
        t = tab("Roof faces")
        fr, self.tv_face = make_table(t, [("f", "Face (side)", 80), ("el", "Roof edge length", 120), ("sl", "Slope length to top", 130),
                                          ("p", "Pitch", 80), ("bl", "Angle left", 90), ("br", "Angle right", 90),
                                          ("zt", "Top vertex height", 120), ("ov", "Overhang (plan)", 110)], height=7)
        fr.pack(fill="x")
        self.face_note = ttk.Label(t, text="", wraplength=1000, bootstyle="secondary")
        self.face_note.pack(anchor="w", pady=6)

        # face templates
        t = tab("Face templates")
        top = ttk.Frame(t)
        top.pack(fill="x", pady=(0, 4))
        ttk.Label(top, text="Show corners of face").pack(side="left")
        self.face_filter = tk.StringVar(value="all")
        cbt = ttk.Combobox(top, textvariable=self.face_filter, values=["all", "0", "1", "2", "3", "4", "5"],
                           state="readonly", width=6)
        cbt.pack(side="left", padx=6)
        cbt.bind("<<ComboboxSelected>>", lambda e: self._fill_templates())
        self.tpl_note = ttk.Label(top, text="", bootstyle="secondary", wraplength=800)
        self.tpl_note.pack(side="left", padx=12)
        fr, self.tv_tpl = make_table(t, [("f", "Face", 50), ("c", "Corner", 55), ("d", "Position", 150), ("x", "x [mm]", 80),
                                         ("y", "y [mm]", 80), ("a", "Angle [°]", 80), ("s", "Side to the next corner", 170)],
                                     height=9)
        fr.pack(side="bottom", fill="x")
        self.fig_faces = Figure(figsize=(10, 4.4), dpi=100)
        self.canvas_faces = FigureCanvasTkAgg(self.fig_faces, master=t)
        self.canvas_faces.get_tk_widget().pack(fill="both", expand=True)

        # disc
        t = tab("Notched disc")
        wrap = ttk.Frame(t)
        wrap.pack(fill="both", expand=True)
        lcol = ttk.Frame(wrap)
        lcol.pack(side="left", fill="both", expand=True)
        rcol = ttk.Frame(wrap)
        rcol.pack(side="left", fill="y", padx=(10, 0))
        self.disc_info = ttk.Label(lcol, text="", justify="left", font=("Segoe UI", 11))
        self.disc_info.pack(anchor="w", pady=(0, 6))
        ttk.Label(lcol, text="DISC TEMPLATE - flat piece, mm relative to the dowel axis / hole centre",
                  font=("Segoe UI", 10, "bold")).pack(anchor="w")
        fr, self.tv_disc = make_table(lcol, [("h", "Hip", 40), ("ax", "Apex x", 65), ("ay", "Apex y", 65), ("ad", "Apex dist.", 70),
                                             ("cx", "Corner x", 65), ("cy", "Corner y", 65), ("cd", "Corner dist.", 80),
                                             ("lg", "Incut sides", 90), ("op", "Opening", 65), ("ed", "Next edge", 80)],
                                      height=6)
        fr.pack(fill="x")
        self.disc_note = ttk.Label(lcol, text="", bootstyle="secondary", wraplength=760)
        self.disc_note.pack(anchor="w", pady=4)
        dcols = [("c", "Corner", 60), ("x", "x [mm]", 80), ("y", "y [mm]", 80), ("d", "Distance to axis", 120),
                 ("a", "Azimuth [°]", 90), ("s", "Side to next", 100), ("ang", "Angle [°]", 90)]
        ttk.Label(lcol, text="INNER hexagon - where the beams' bottom-tip lines cross the disc height",
                  font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(6, 0))
        fr, self.tv_in = make_table(lcol, dcols, height=6)
        fr.pack(fill="x")
        ttk.Label(lcol, text="OUTER hexagon - where the beams' top edges cross the disc height",
                  font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(8, 0))
        fr, self.tv_out = make_table(lcol, dcols, height=6)
        fr.pack(fill="x")
        ttk.Label(lcol, bootstyle="secondary", wraplength=760, text=(
            "The beam body fills the radial gap between the inner and outer hexagon.")).pack(anchor="w", pady=4)
        self.fig_disc = Figure(figsize=(4.2, 4.2), dpi=100)
        self.canvas_disc = FigureCanvasTkAgg(self.fig_disc, master=rcol)
        self.canvas_disc.get_tk_widget().pack(fill="both", expand=True)

        # slats
        t = tab("Roofing tiles")
        top = ttk.Frame(t)
        top.pack(fill="x", pady=(0, 4))
        ttk.Label(top, text="Show face").pack(side="left")
        self.slat_filter = tk.StringVar(value="all")
        cbf = ttk.Combobox(top, textvariable=self.slat_filter, values=["all", "0", "1", "2", "3", "4", "5"],
                           state="readonly", width=6)
        cbf.pack(side="left", padx=6)
        cbf.bind("<<ComboboxSelected>>", lambda e: self._fill_slats())
        self.slat_note = ttk.Label(top, text="", bootstyle="secondary")
        self.slat_note.pack(side="left", padx=12)
        fr, self.tv_slat = make_table(t, [("f", "Face", 45), ("k", "Course", 55), ("s", "From eave", 70), ("w", "Width", 55),
                                          ("z0", "Height from", 80), ("z1", "Height to", 70), ("lo", "Long", 62),
                                          ("sh", "Short", 62), ("lu", "Long under", 78), ("su", "Short under", 82),
                                          ("ml", "Miter L", 58), ("mr", "Miter R", 58), ("bl", "Bevel L", 58),
                                          ("br", "Bevel R", 58), ("lf", "Lift", 48), ("ti", "Tilt", 48)], height=20)
        fr.pack(fill="both", expand=True)
        ttk.Label(t, bootstyle="secondary", wraplength=1000, text=(
            "Long / Short: the parallel edges of the visible surface of the tile (long = lower). Under: the same edges on the underside. "
            "Miter: end cut away from a square cut. Bevel: saw tilt if you mitre the tile ends onto the neighbouring face "
            "(ignore it for a butt joint). Lift: height of the lower edge above the beams. Tilt: how much the tile is tilted. "
            "L / R = left / right end seen from outside. Lengths in mm, angles in degrees.")
                  ).pack(anchor="w", pady=4)

        # report
        t = tab("Text report")
        bar = ttk.Frame(t)
        bar.pack(fill="x", pady=(0, 4))
        ttk.Button(bar, text="Copy", bootstyle="secondary-outline", command=self.copy_report).pack(side="left")
        ttk.Button(bar, text="Save as .txt…", bootstyle="secondary-outline", command=self.save_report).pack(side="left", padx=6)
        wrap = ttk.Frame(t)
        wrap.pack(fill="both", expand=True)
        self.report = tk.Text(wrap, wrap="none", font=("Consolas", 10), undo=False)
        sy = ttk.Scrollbar(wrap, orient="vertical", command=self.report.yview)
        sx = ttk.Scrollbar(wrap, orient="horizontal", command=self.report.xview)
        self.report.configure(yscrollcommand=sy.set, xscrollcommand=sx.set)
        sy.pack(side="right", fill="y")
        sx.pack(side="bottom", fill="x")
        self.report.pack(side="left", fill="both", expand=True)

    def _build_status(self):
        self.status = ttk.Label(self, text="", anchor="w", padding=(10, 4), bootstyle="inverse-secondary")
        self.status.pack(side="bottom", fill="x")

    # ----- input handling --------------------------------------------------------
    def _changed(self):
        if self._loading:
            return
        self.update_states()
        if self.v["auto"].get():
            if self._after_id:
                self.after_cancel(self._after_id)
            self._after_id = self.after(500, self.calculate)

    def update_states(self):
        try:
            tot = sum(float(self.v[f"angle{i}"].get().replace(",", ".")) for i in range(6))
            self.angle_sum.configure(text=f"Sum of the angles: {tot:.2f}°  (needs 720°)")
        except ValueError:
            self.angle_sum.configure(text="Sum of the angles: -")
        mode = self.v["apex_mode"].get()
        for k in ("apex_x", "apex_y"):
            self.entries[k].configure(state="normal" if mode == "manual" else "disabled")
        for k in ("apex_ca", "apex_da", "apex_cb", "apex_db"):
            self.entries[k].configure(state="normal" if mode == "corners" else "disabled")
        omode = OVERHANG_MODES.get(self.v["overhang_mode"].get(), "horizontal")
        self.overhang_label.configure(text="Overhang on the ground" if omode == "horizontal" else "Overlap with the walls")
        drive = self.v["drive"].get()
        self.ref_box.configure(state="disabled" if drive == "height" else "readonly")
        txt, unit = {"height": ("Spine apex height H", "mm"), "dihedral": ("Dihedral between faces", "°"),
                     "pitch": ("Pitch (roof to baseplate)", "°")}.get(drive, ("Value", ""))
        self.value_label.configure(text=txt)
        self.value_unit.configure(text=unit)

    def num(self, key, label, low=None, high=None, strict_low=False):
        raw = str(self.v[key].get()).strip().replace(",", ".")
        try:
            x = float(raw)
        except ValueError:
            raise InputError(key, f"{label}: '{raw}' is not a number")
        if not math.isfinite(x):
            raise InputError(key, f"{label}: not a valid number")
        if low is not None and (x < low or (strict_low and x == low)):
            raise InputError(key, f"{label} must be {'greater than' if strict_low else 'at least'} {low:g}")
        if high is not None and x > high:
            raise InputError(key, f"{label} must be at most {high:g}")
        return x

    def read_inputs(self):
        sides = [self.num(f"side{i}", f"Side {i}", 0, strict_low=True) for i in range(6)]
        angles = [self.num(f"angle{i}", f"Angle {i}", 0, 180, strict_low=True) for i in range(6)]
        mode = self.v["apex_mode"].get()
        if mode == "centroid":
            apex = "centroid"
        elif mode == "manual":
            apex = (self.num("apex_x", "Central beam x"), self.num("apex_y", "Central beam y"))
        else:
            ca, cb = int(self.num("apex_ca", "Corner A", 0, 5)), int(self.num("apex_cb", "Corner B", 0, 5))
            if ca == cb:
                raise InputError("apex_cb", "The two corners for the central beam position must differ")
            apex = {"from_corners": ((ca, self.num("apex_da", "Distance A", 0, strict_low=True)),
                                     (cb, self.num("apex_db", "Distance B", 0, strict_low=True)))}
        ref = self.v["ref"].get()
        return dict(
            sides=sides, angles=angles, apex=apex,
            bungalow_height=self.num("bungalow_height", "Bungalow height", 0),
            beam_side=self.num("beam_side", "Hip beam side", 0),
            overhang=self.num("overhang", "Overhang", 0),
            overhang_mode=OVERHANG_MODES.get(self.v["overhang_mode"].get(), "horizontal"),
            drive=self.v["drive"].get(), value=self.num("value", "Roof shape value", 0, strict_low=True),
            ref="mean" if ref == "mean" else int(ref),
            disc_height=self.num("disc_height", "Disc height", 0, strict_low=True),
            dowel_d=self.num("dowel_d", "Dowel diameter", 0),
            notch_leg=self.num("notch_leg", "Incut side length", 0, strict_low=True),
            slat_width=self.num("slat_width", "Tile width", 0, strict_low=True),
            slat_overlap=self.num("slat_overlap", "Tile overlap"),
            tile_thickness=self.num("tile_thickness", "Tile thickness", 0),
            stacking=self.v["stacking"].get(),
            slat_top=self.num("slat_top", "Tile stop distance", 0),
            face_cut=self.num("face_cut_h", "Face cut height", 0, strict_low=True) if self.v["face_cut_on"].get() else None,
            face_offset=self.num("face_offset", "Template surface offset", 0),
            sig_len=self.num("sig_len", "Length uncertainty", 0, strict_low=True),
            sig_ang=self.num("sig_ang", "Angle uncertainty", 0, strict_low=True))

    # ----- the calculation --------------------------------------------------------
    def calculate(self):
        self._after_id = None
        for e in self.entries.values():
            try:
                e.configure(bootstyle="default")
            except Exception:
                pass
        try:
            inp = self.read_inputs()
        except InputError as err:
            try:
                self.entries[err.key].configure(bootstyle="danger")
            except Exception:
                pass
            self.set_status(str(err), "danger")
            return
        try:
            res = self.compute(inp)
        except Exception as err:                              # engine refused these numbers
            self.set_status(f"Cannot compute: {err}", "danger")
            return
        self.res, self.inp = res, inp
        self.show(res, inp)
        warn = res["warnings"]
        if warn:
            self.set_status("  |  ".join(warn), "warning")
        else:
            self.set_status(f"OK - spine apex H = {res['roof'].H:.1f} mm, mean pitch {res['roof'].pitch.mean():.2f}°, "
                            f"mean dihedral {res['roof'].dihedral.mean():.2f}°", "success")
        self._save_last()

    def compute(self, inp):
        roof = eng.build_roof(inp["sides"], inp["angles"], apex=inp["apex"], drive=inp["drive"], value=inp["value"],
                              ref=inp["ref"], sig_len=inp["sig_len"], sig_ang_deg=inp["sig_ang"])
        surf = eng.Surface(roof, inp["beam_side"])
        warnings = list(roof.warnings) + surf.apply_overhang(inp["overhang_mode"], inp["overhang"])
        if surf.overlap > inp["bungalow_height"]:
            warnings.append(f"The roof hangs {surf.overlap:.1f} mm below the top of the walls: lower than the bottom of "
                            f"the bungalow ({inp['bungalow_height']:g} mm)")
        slats = eng.slat_table(surf, inp["slat_width"], inp["slat_overlap"], inp["slat_top"],
                               inp["tile_thickness"], inp["stacking"])
        disc_h = inp["disc_height"]
        if not 0 < disc_h < roof.H:
            used = 0.5 * roof.H
            warnings.append(f"Disc height {disc_h:g} mm is not below the spine apex (H = {roof.H:.1f} mm) - "
                            f"showing {used:.1f} mm instead; lower the disc height")
            disc_h = used
        hips = eng.hip_table(roof, surf, disc_h)
        spine, ridge = eng.disc_hexagons(roof, surf, disc_h)
        faces = eng.face_templates(surf, slats, inp["face_cut"], inp["face_offset"])
        disc = eng.disc_template(roof, surf, disc_h, inp["notch_leg"], 90.0, inp["dowel_d"])
        eng.SIGMA_LEN_MM, eng.SIGMA_ANG_DEG = inp["sig_len"], inp["sig_ang"]    # used by the report's warning
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            eng.print_report(roof, surf, inp["sides"], inp["angles"], inp["drive"], inp["value"], inp["ref"], slats,
                             inp["slat_width"], inp["slat_overlap"], disc_h, inp["bungalow_height"], inp["overhang"],
                             inp["tile_thickness"], inp["stacking"], faces, disc, inp["overhang_mode"])
        text = buf.getvalue()
        if warnings:
            text = "\n".join("!! " + w for w in warnings) + "\n\n" + text
        return dict(gap=eng.polygon_gap(inp["sides"], inp["angles"]),
                    roof=roof, surf=surf, slats=slats, hips=hips, spine=spine, ridge=ridge,
                    faces=faces, disc=disc, disc_h=disc_h, warnings=warnings, report=text)

    # ----- showing results ---------------------------------------------------------
    def show(self, res, inp):
        roof, surf, hips = res["roof"], res["surf"], res["hips"]
        n, b, z = roof.n, inp["bungalow_height"], res["disc_h"]

        # model
        view = (self.fig.axes[0].elev, self.fig.axes[0].azim) if self.fig.axes and hasattr(self.fig.axes[0], "elev") else None
        draw_model(self.fig, res, z, view)
        self.canvas.draw_idle()
        self._draw_house()

        # summary
        rows, tags = [], []

        def H(t):
            rows.append((t, "", "")); tags.append("h")

        def R(q, v, u=""):
            rows.append((q, v, u)); tags.append("")
        H("Roof angles")
        R("Pitch (roof to baseplate), mean", f2(roof.pitch.mean()), "°")
        for i in range(n):
            R(f"     pitch, face {i}", f2(roof.pitch[i]), "°")
        R("Dihedral between faces, mean", f2(roof.dihedral.mean()), "°")
        for j in range(n):
            R(f"     dihedral, hip {j}", f2(roof.dihedral[j]), "°")
        R("Spine apex height H (above roof start)", f2(roof.H), "mm")
        H("Heights from the bottom of the bungalow")
        R("Roof start (top of the bungalow sticks)", f2(b, 1), "mm")
        R("Notched disc", f2(b + z, 1), "mm")
        R("Spine apex (virtual point)", f2(b + roof.H, 1), "mm")
        R("Roof surface top, lowest face", f2(b + surf.top[:, 2].min(), 1), "mm")
        R("Roof surface top, highest face", f2(b + surf.top[:, 2].max(), 1), "mm")
        H("Notched disc")
        R("Height above the roof start", f2(z, 1), "mm")
        R("Inner hexagon, longest side", f2(eng.poly_stats(res["spine"])[0].max()), "mm")
        R("Outer hexagon, longest side", f2(eng.poly_stats(res["ridge"])[0].max()), "mm")
        R("Disc template, overall width", f2(res["disc"]["extent"][0], 1), "mm")
        R("Disc template, overall depth", f2(res["disc"]["extent"][1], 1), "mm")
        H("Overhang and beam length")
        ov = surf.overhang_side
        R("Overlap with the walls (roof edge below the wall top)", f2(surf.overlap, 1), "mm")
        R("Overhang on the ground, mean", f2(ov.mean(), 1), "mm")
        R("Overhang on the ground, min .. max", f"{ov.min():.1f} .. {ov.max():.1f}", "mm")
        R("Beam end beyond the wall corner (diagonal), mean", f2(np.mean([h["tip_shift_plan"] for h in hips])), "mm")
        R("Roof edge beyond the wall corner (diagonal), mean", f2(np.mean([h["roof_edge_shift_plan"] for h in hips])), "mm")
        R("Beam part below the wall top (along the beam), mean", f2(np.mean([h["extra_len_ridge"] for h in hips])), "mm")
        H("Hip beams")
        R("Beam length, shortest", f2(min(h["length"] for h in hips)), "mm")
        R("Beam length, longest", f2(max(h["length"] for h in hips)), "mm")
        R("Remaining diagonal D, mean", f2(surf.diag.mean(), 3), "mm")
        R("Tip to cut plane, mean", f2(surf.t_beam.mean(), 3), "mm")
        H("Central beam (plan, corner 0 = origin)")
        R("x", f2(roof.axy[0], 1), "mm")
        R("y", f2(roof.axy[1], 1), "mm")
        H("Roofing tiles")
        tot = sum(r["long"] for r in res["slats"])
        R("Tile thickness / stacking", f"{inp['tile_thickness']:g} / {inp['stacking']}", "mm")
        R("Overlap of the roofing tiles", f2(inp["slat_overlap"], 1), "mm")
        R("Number of tiles", str(len(res["slats"])), "")
        R("Total length of the long edges", f2(tot / 1000, 2), "m")
        fill(self.tv_sum, rows, tags)

        # hexagon tab
        fits = []
        for i in range(n):
            fits.append((i, f2(inp["sides"][i]), f2(roof.fit_sides[i]), f"{roof.fit_sides[i] - inp['sides'][i]:+.2f}",
                         f2(inp["angles"][i]), f2(roof.fit_angles[i]), f"{roof.fit_angles[i] - inp['angles'][i]:+.2f}"))
        fill(self.tv_fit, fits)
        wl = np.max(np.abs(roof.fit_sides - inp["sides"]))
        wa = np.max(np.abs(roof.fit_angles - inp["angles"]))
        bad = wl > 2 * inp["sig_len"] or wa > 2 * inp["sig_ang"]
        self.fit_note.configure(
            text=(f"Sum of measured angles {sum(inp['angles']):.2f}° (must be 720°). Walking around the hexagon with your sides and "
                  f"angles you end {res['gap']:.2f} mm from the start. Largest correction by the fit: {wl:.2f} mm / {wa:.2f}°. "
                  + ("The measurements contradict each other by more than the tolerance - re-measure the rows with the biggest diff."
                     if bad else "The measurements are consistent.")),
            bootstyle="danger" if bad else "success")
        fill(self.tv_xy, [(j, f2(roof.P_base[j][0], 1), f2(roof.P_base[j][1], 1), f2(surf.eave[j][0], 1),
                           f2(surf.eave[j][1], 1), f2(surf.eave[j][2], 1)) for j in range(n)])

        # beams
        fill(self.tv_beam, [(h["corner"], f2(h["length"]), f2(h["elevation"]), f2(h["seat_cut"]), f2(h["dihedral"]),
                             f2(h["cut_tilt"]), f2(h["peak_above_diag"], 3), f2(h["remaining_diag"], 3),
                             f2(h["tip_to_cut_plane"], 3), f"{h['tip_shift_plan']:+.1f}", f"{h['roof_edge_shift_plan']:+.1f}",
                             f"{h['extra_len_ridge']:+.1f}", f2(h["azimuth"], 1)) for h in hips])

        # faces
        fill(self.tv_face, [(i, f2(surf.eave_len[i]), f2(surf.slope_len[i]), f2(roof.pitch[i]), f2(surf.beta[i]),
                             f2(surf.gamma[i]), f2(surf.top[i][2]), f2(surf.overhang_side[i])) for i in range(n)])
        spread = surf.top[:, 2].max() - surf.top[:, 2].min()
        self.face_note.configure(text=f"The six face tops differ in height by {spread:.2f} mm (0 for a regular roof). "
                                      "Angle left / right = angle between the roof-edge line and the left / right hip, seen on the face.")

        # disc
        self.disc_info.configure(text=(f"Disc height above the roof start:  {z:.1f} mm\n"
                                       f"Disc height above the bottom of the bungalow:  {b + z:.1f} mm"))
        for tv, Q in ((self.tv_in, res["spine"]), (self.tv_out, res["ridge"])):
            s_, a_ = eng.poly_stats(Q)
            rr = []
            for j in range(n):
                v = Q[j] - roof.axy
                rr.append((j, f2(v[0]), f2(v[1]), f2(np.linalg.norm(v)), f2(math.degrees(math.atan2(v[1], v[0])) % 360, 1),
                           f2(s_[j]), f2(a_[j])))
            fill(tv, rr)

        # disc template
        dsc = res["disc"]
        fill(self.tv_disc, [(j, f2(dsc["apex"][j][0]), f2(dsc["apex"][j][1]), f2(dsc["apex_radius"][j]),
                             f2(dsc["corners"][j][0]), f2(dsc["corners"][j][1]), f2(np.linalg.norm(dsc["corners"][j])),
                             f"{dsc['leg_prev'][j]:.2f} / {dsc['leg_next'][j]:.2f}", f2(dsc["opening"][j]),
                             f2(dsc["straight"][j])) for j in range(n)])
        self.disc_note.configure(text=(
            f"90° incut at every corner, both sides {dsc['leg']:.1f} mm; the beam's bottom tip lies in the incut apex. "
            f"Dowel hole {dsc['dowel']:.1f} mm at (0, 0). Overall size {dsc['extent'][0]:.1f} x {dsc['extent'][1]:.1f} mm. "
            "Next edge = straight edge between this incut and the next one."))
        self.fig_disc.clf()
        axd = self.fig_disc.add_subplot(111)
        eng.draw_disc(axd, dsc, fs=6)
        axd.set_title("Disc template (true proportions)", fontsize=9)
        axd.margins(0.12)
        axd.tick_params(labelsize=7)
        axd.grid(alpha=0.25)
        self.fig_disc.subplots_adjust(left=0.12, right=0.97, bottom=0.1, top=0.92)
        self.canvas_disc.draw_idle()

        # face templates
        self.fig_faces.clf()
        for i, f in enumerate(res["faces"]):
            axf = self.fig_faces.add_subplot(2, 3, i + 1)
            eng.draw_face(axf, f, fs=6)
            axf.set_title(f"Face {i}", fontsize=8)
            axf.axis("off")
            axf.margins(0.14)
        self.fig_faces.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.95, wspace=0.05, hspace=0.12)
        self.canvas_faces.draw_idle()
        self._fill_templates()
        f0 = res["faces"][0]
        self.tpl_note.configure(text=(
            ("Surface: the beam cuts" if abs(f0["offset"]) < 1e-9 else f"Surface: {f0['offset']:g} mm above the beam cuts")
            + (f"; faces end at {f0['cut_height']:g} mm above the roof start. " if f0["truncated"] else "; full triangles. ")
            + "A = lower left, B = lower right seen from outside; x along the lower edge, y up the slope; true lengths."))

        # slats
        self.slat_rows_all = res["slats"]
        self._fill_slats()

        # report
        self.report.configure(state="normal")
        self.report.delete("1.0", "end")
        self.report.insert("1.0", res["report"])
        self.report.configure(state="normal")

    def _draw_house(self):
        if not self.res:
            return
        r, inp = self.res, self.inp
        view = None
        if self.fig_house.axes and hasattr(self.fig_house.axes[0], "elev"):
            view = (self.fig_house.axes[0].elev, self.fig_house.axes[0].azim)
        eng.draw_house(self.fig_house, r["roof"], r["surf"], inp["bungalow_height"], r["slats"], r["disc_h"],
                       inp["dowel_d"], int(self.house_side.get()), inp["tile_thickness"], r["disc"], view,
                       "hip" if self.house_detail.get().startswith("Hip") else "side")
        self.canvas_house.draw_idle()

    def fix_angles(self):
        try:
            sides = [self.num(f"side{i}", f"Side {i}", 0, strict_low=True) for i in range(6)]
            angles = [self.num(f"angle{i}", f"Angle {i}", 0, 180, strict_low=True) for i in range(6)]
        except InputError as err:
            self.set_status(str(err), "danger")
            return
        label = self.v["fix_method"].get()
        if label not in FIX_LABELS:
            label = FIX_DEFAULT
            self.v["fix_method"].set(label)
        method = FIX_LABELS[label]
        r = eng.fix_angle_sum(sides, angles, method)
        if abs(r["delta"]) < 5e-4 and (method != "closing" or r["gap_before"] < 0.05):
            if method == "closing":
                messagebox.showinfo("Angle sum", f"The angles already add up to {sum(angles):.3f}° and the hexagon closes "
                                                  f"({r['gap_before']:.2f} mm): nothing to change.")
            else:
                messagebox.showinfo("Angle sum", f"The angles already add up to {sum(angles):.3f}°: nothing to divide.")
            return
        self._undo_angles = [self.v[f"angle{i}"].get() for i in range(6)]
        self._loading = True
        for i in range(6):
            self.v[f"angle{i}"].set(f"{r['angles'][i]:.5f}".rstrip("0").rstrip("."))
        self._loading = False
        self.update_states()
        self.calculate()
        what = "missing" if r["delta"] > 0 else "too many"
        lines = [f"The angles added up to {sum(angles):.3f}°: {abs(r['delta']):.3f}° {what}.",
                 f"Corrected with: {label}", ""]
        for i in range(6):
            lines.append(f"  corner {i}:  {angles[i]:.3f}°  ->  {r['angles'][i]:.3f}°   ({r['shares'][i]:+.3f}°)")
        lines += ["", f"Net change {r['shares'].sum():+.3f}° (the difference to 720°); "
                      f"individual changes from {r['shares'].min():+.3f}° to {r['shares'].max():+.3f}°",
                  f"Walking around the hexagon with your sides: {r['gap_before']:.2f} mm -> {r['gap_after']:.2f} mm from the start",
                  f"Largest distance from 120°: {r['dev_before']:.2f}° -> {r['dev_after']:.2f}°"]
        if np.max(np.abs(r["shares"])) > 1.5:
            lines += ["", "Some corrections are large (over 1.5°): one of the measurements is probably off - re-measure it."]
        if r["note"]:
            lines += ["", r["note"]]
        lines += ["", "Use Undo to get your measured angles back."]
        messagebox.showinfo("Angle sum fixed", "\n".join(lines))

    def undo_angles(self):
        old = getattr(self, "_undo_angles", None)
        if not old:
            messagebox.showinfo("Undo", "Nothing to undo.")
            return
        self._loading = True
        for i in range(6):
            self.v[f"angle{i}"].set(old[i])
        self._loading = False
        self._undo_angles = None
        self.update_states()
        self.calculate()

    def _fill_templates(self):
        if not self.res:
            return
        sel = self.face_filter.get()
        rows = []
        for f in self.res["faces"]:
            if sel != "all" and f["face"] != int(sel):
                continue
            for k, (nm, ds) in enumerate(zip(f["letters"], f["desc"])):
                rows.append((f["face"], nm, ds, f2(f["V"][k][0]), f2(f["V"][k][1]), f2(f["angles"][k]),
                             f"{f['side_names'][k]} = {f['sides'][k]:.2f}"))
        fill(self.tv_tpl, rows)

    def _fill_slats(self):
        sel = self.slat_filter.get()
        rows = [r for r in self.slat_rows_all if sel == "all" or r["face"] == int(sel)]
        fill(self.tv_slat, [(r["face"], r["course"], f2(r["s_from"]), f2(r["width"]), f2(r["height_from"]), f2(r["height_to"]),
                             f2(r["long"]), f2(r["short"]), f2(r["long_under"]), f2(r["short_under"]),
                             f2(r["miter_l"]), f2(r["miter_r"]), f2(r["bevel_l"]), f2(r["bevel_r"]),
                             f2(r["lift"], 1), f2(r["tilt"], 1))
                            for r in rows])
        per = {}
        for r in self.slat_rows_all:
            per[r["face"]] = per.get(r["face"], 0) + 1
        self.slat_note.configure(text="tiles per face: " + ", ".join(f"{k}: {v}" for k, v in per.items())
                                 + f"   total {len(self.slat_rows_all)}   long edges {sum(r['long'] for r in self.slat_rows_all) / 1000:.2f} m (+10-15 % spare)")

    def set_status(self, text, kind):
        self.status.configure(text=text, bootstyle=f"inverse-{kind}")

    # ----- buttons ----------------------------------------------------------------------
    def reset(self):
        if not messagebox.askyesno("Reset", "Put all inputs back to the example values?"):
            return
        self._set_all(DEFAULTS)

    def _set_all(self, data):
        self._loading = True
        for k, var in self.v.items():
            if k in data:
                try:
                    var.set(bool(data[k]) if k in BOOL_KEYS else str(data[k]))
                except Exception:
                    pass
        self._sanitize()
        self._loading = False
        self.update_states()
        self.calculate()

    def _snapshot(self):
        return {k: (bool(v.get()) if k in BOOL_KEYS else str(v.get())) for k, v in self.v.items()}

    def save_inputs(self):
        os.makedirs(INPUTS_DIR, exist_ok=True)
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("Inputs", "*.json")],
                                            initialdir=INPUTS_DIR, initialfile="birdhouse_inputs_named.json")
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(self._snapshot(), fh, indent=1)

    def load_inputs(self):
        start = INPUTS_DIR if os.path.isdir(INPUTS_DIR) else HERE
        path = filedialog.askopenfilename(filetypes=[("Inputs", "*.json")], initialdir=start)
        if path:
            try:
                with open(path, encoding="utf-8") as fh:
                    self._set_all(json.load(fh))
            except Exception as err:
                messagebox.showerror("Load inputs", str(err))

    def export_csv(self):
        if not self.res:
            messagebox.showinfo("Export", "Nothing calculated yet.")
            return
        output_dir = eng.output_path("cutlist").parent
        path = filedialog.asksaveasfilename(defaultextension=".csv", initialdir=output_dir, initialfile="cutlist",
                                            filetypes=[("CSV prefix", "*.csv")])
        if path:
            prefix = eng.output_path(os.path.splitext(path)[0])
            eng.write_csv(prefix, self.res["slats"], self.res["hips"])
            self.set_status(f"Wrote {prefix}_slats.csv and {prefix}_hips.csv", "success")

    def export_templates(self):
        if not self.res:
            messagebox.showinfo("Templates", "Nothing calculated yet.")
            return
        output_dir = eng.output_path("birdhouse_templates.pdf").parent
        path = filedialog.asksaveasfilename(defaultextension=".pdf", initialdir=output_dir, initialfile="birdhouse_templates.pdf",
                                            filetypes=[("PDF", "*.pdf")])
        if not path:
            return
        path = eng.output_path(path)
        r = self.res
        info = (f"roof pitch {r['roof'].pitch.mean():.1f}\u00b0, spine apex H {r['roof'].H:.1f} mm, "
                f"disc at {r['disc_h']:.1f} mm; sides measured: " + ", ".join(f"{v:g}" for v in self.inp["sides"]))
        try:
            notes = eng.export_templates_pdf(path, r["faces"], r["disc"], info)
        except Exception as err:                              # e.g. the PDF is open in a viewer
            messagebox.showerror("Templates", f"Could not write the PDF:\n{err}")
            return
        self.set_status(f"Wrote {path}: the disc and {len(r['faces'])} faces, true size - print at 100 %", "success")
        if notes:
            messagebox.showwarning("Templates", "\n".join(notes))

    def copy_report(self):
        self.clipboard_clear()
        self.clipboard_append(self.report.get("1.0", "end"))
        self.set_status("Report copied to the clipboard", "success")

    def save_report(self):
        output_dir = eng.output_path("roof_report.txt").parent
        path = filedialog.asksaveasfilename(defaultextension=".txt", initialdir=output_dir, initialfile="roof_report.txt",
                                            filetypes=[("Text", "*.txt")])
        if path:
            path = eng.output_path(path)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(self.report.get("1.0", "end"))

    def _save_last(self):
        try:
            os.makedirs(INPUTS_DIR, exist_ok=True)
            with open(SAVE_FILE, "w", encoding="utf-8") as fh:
                json.dump(self._snapshot(), fh, indent=1)
        except OSError:
            pass

    def _load_last(self):
        data = None
        for path in (SAVE_FILE, DUMMY_FILE):                 # last session first, else the example inputs
            try:
                with open(path, encoding="utf-8") as fh:
                    data = json.load(fh)
                break
            except (OSError, ValueError):
                continue
        if data is None:
            return
        for k, var in self.v.items():
            if k in data:
                try:
                    var.set(bool(data[k]) if k in BOOL_KEYS else str(data[k]))
                except Exception:
                    pass

    def _sanitize(self):
        if self.v["overhang_mode"].get() not in OVERHANG_MODES:
            self.v["overhang_mode"].set(OVERHANG_DEFAULT)
        if self.v["fix_method"].get() not in FIX_LABELS:
            self.v["fix_method"].set(FIX_DEFAULT)

    def _on_close(self):
        self._save_last()
        self.destroy()


if __name__ == "__main__":
    App().mainloop()
