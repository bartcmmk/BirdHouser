"""
birdhouse_roof.py  -  roof calculator for an (irregular) hexagonal pyramid roof
built from hip beams + horizontal slats.   (v3)

HOW TO USE
    1. Edit the INPUT block below (measurements in mm / degrees).
    2. Run:  python birdhouse_roof.py
             python birdhouse_roof.py --no-plot          (text report only)
             python birdhouse_roof.py --save roof.png    (save the figure in output/)
             python birdhouse_roof.py --csv cutlist      (save CSVs in output/)
    Generated files go in output/ beside this script; the folder is created if needed.
    Needs: numpy, scipy, matplotlib   (pip install numpy scipy matplotlib)

NEW IN THIS VERSION
    * Roofing tiles overlap (OVERLAP_ROOFING_TILES), have a thickness (ROOFING_TILE_THICKNESS) and stand
      off the beams (TILE_STACKING); their lengths are computed on the raised surfaces.
    * disc_template(): the notched disc as a flat piece (90 degree incuts, dowel hole), true size.
    * face_templates(): every roof face as a flat piece with all corners, sides and angles.
    * python birdhouse_roof.py --templates print.pdf  writes both as 1:1 print-outs.

THE MODEL
    * "Roof start" = the horizontal plane through the top of the bungalow sticks (z = 0).
      The hexagon you measure lies in that plane.
    * Every hip beam is a square bar (side BEAM_SIDE) standing on its corner. Its top corner
      is cut off by two planes that end exactly in the left and right corners of the diamond,
      leaving a ridge with the roof's dihedral angle. The slats lie on these cut planes.
    * SPINE = the bottom-tip line of a beam. The six spines run from the six beam tips (z = 0)
      up to the central beam axis, where they would meet at height H ("spine apex"). Physically
      the beams stop at the notched disc below that point, so H is a virtual point.
    * The ROOF SURFACE (cut planes) lies above and outside the spine pyramid, by the distance from
      the beam's bottom tip to its cut plane (13.9 mm for a 15 mm beam at 135 deg).
    * The beams rest with their bottom tip on the top corners of the bungalow walls (your measured
      hexagon) and run on downwards past them: the roof hangs over the walls like a skirt. The top
      of the roof does not move; only the lower end of the beams (and the roof edge) goes lower.
      OVERHANG_MODE says how you give the size of that skirt:
        "horizontal"  OVERHANG = mm on the ground between the wall and the lowest edge of the roof
                      (perpendicular to the wall, mean of the six sides)
        "vertical"    OVERHANG = mm that the beams hang down along the walls (vertical overlap)
      The other number is calculated.
    * Slats are exactly horizontal; every face is a plane, so every slat is a trapezoid.

CONVENTIONS  (look from ABOVE)
    * Corners are numbered 0..5 counter-clockwise; side i runs from corner i to corner i+1.
    * Angle i is the INTERIOR angle at corner i (between side i-1 and side i).
    * Hip j = beam on corner j, shared by face j-1 and face j.
    * Face i is seen from OUTSIDE with corner i on its LEFT and corner i+1 on its RIGHT.
    * Internally corner 0 is the origin and corner 1 lies on the +x axis.
    * "Dihedral" = INTERIOR angle between two neighbouring roof faces (180 = flat roof).
    * "Pitch"    = angle between a roof face and the horizontal (= angle to the baseplate).
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

OUTPUT_DIR = Path(__file__).resolve().parent / "output"


def output_path(path):
    OUTPUT_DIR.mkdir(exist_ok=True)
    return OUTPUT_DIR / Path(path).name


# =============================================================================
#                                   INPUT
# =============================================================================
# Measurements of the hexagon on top of the bungalow sticks (EXAMPLE VALUES - replace them).
SIDES = [150.0, 152.0, 149.0, 151.0, 150.0, 148.0]     # mm, side i = corner i -> i+1
ANGLES = [120.0, 119.0, 121.0, 120.0, 120.5, 119.5]    # deg, interior angle at corner i

# Height from the bottom of the bungalow up to the roof start (top of the sticks).
BUNGALOW_HEIGHT = 100.0                                 # mm   (EXAMPLE VALUE - replace it)

# Hip beam: side of the square cross-section (the beam stands on its corner).
BEAM_SIDE = 15.0                                        # mm   (0 = ignore beam thickness)

# How far does the roof hang over the walls? The beams rest on the top corners of the walls and
# end lower down, along the outside of the walls. The top of the roof stays where it is.
#   OVERHANG_MODE = "horizontal": OVERHANG = mm on the ground between the wall and the lowest edge of
#                                 the roof (perpendicular to the wall, plan view)
#   OVERHANG_MODE = "vertical":   OVERHANG = mm the beams overlap the walls (how far the lowest edge
#                                 of the roof hangs below the top of the walls)
OVERHANG_MODE = "horizontal"
OVERHANG = 25.0                                         # mm

# Where is the central beam, seen from above?
#   "centroid"                              -> centre of area of the hexagon
#   (x, y)                                  -> coordinates in mm (corner 0 = (0,0), corner 1 on +x)
#   {"from_corners": ((0, 112.0), (3, 118.5))}
#                                           -> beam is 112.0 mm from corner 0 and 118.5 mm from
#                                              corner 3 (plan-view distances; handy to measure)
APEX = "centroid"

# Which quantity do YOU choose?  The other two are computed.
#   DRIVE = "height"    VALUE = spine-apex height H in mm above the roof start
#   DRIVE = "dihedral"  VALUE = interior angle between two roof faces in degrees (e.g. 135)
#   DRIVE = "pitch"     VALUE = angle between a roof face and horizontal in degrees (e.g. 49)
# On an irregular hexagon each hip / face has its own value, so say which one is the reference:
#   REF = 0..5   -> dihedral: hip at corner REF;   pitch: face on side REF
#   REF = "mean" -> average over all six
DRIVE = "pitch"
VALUE = 49.0
REF = "mean"

# Notched hexagon disc on the central beam (the piece the hips rest in)
DISC_HEIGHT = 110.0          # mm above the roof start (top of the bungalow sticks)
DOWEL_DIAMETER = 20.0        # mm, round central beam = hole in the disc (EXAMPLE VALUE - measure yours)
DISC_NOTCH_LEG = 10.0        # mm, each of the two sides of the 90 degree incut at every disc corner

# Roofing tiles (slats)
SLAT_WIDTH = 35.0            # mm, tile width measured ALONG the slope
OVERLAP_ROOFING_TILES = 5.0  # mm, how much each tile is covered by the tile above it, measured along
                             #     the slope (0 = edge to edge; a negative number leaves a gap)
ROOFING_TILE_THICKNESS = 4.0 # mm
TILE_STACKING = "shingle"    # how the overlapping tiles lie on the beams:
                             #   "shingle"    bottom tile lies flat; every other tile rests with its LOWER edge
                             #                on the tile below (lifted by one thickness) and its upper edge on
                             #                the roof - like roof shingles
                             #   "cumulative" every tile lies parallel on top of the one below, so each course
                             #                sits one more thickness above the beams than the course before
                             #   "flat"       no stacking (all tiles directly on the beams)
SLAT_TOP_BELOW_APEX = 0.0    # mm, tiles stop this far (vertically) below the lowest face top

# Cardboard templates of the roof faces (flat pieces, printed 1:1)
FACE_CUT_HEIGHT = None       # mm above the roof start where the faces end; None = full triangles to the top
FACE_TEMPLATE_OFFSET = 0.0   # mm, template surface above the beam cuts (0 = on the beams; 4 = under the
                             #     lowest tile's top surface, etc.)

# How far off your measurements may be before the fit complains (1 sigma)
SIGMA_LEN_MM = 1.0
SIGMA_ANG_DEG = 1.0
# =============================================================================


# ------------------------------- helpers -------------------------------------
def interior_angle(P: np.ndarray, j: int) -> float:
    """Interior angle (rad) at corner j of a counter-clockwise polygon."""
    n = len(P)
    b = P[(j + 1) % n] - P[j]
    a = P[j - 1] - P[j]
    return math.atan2(b[0] * a[1] - b[1] * a[0], float(b @ a)) % (2 * math.pi)


def angle3(u: np.ndarray, v: np.ndarray) -> float:
    """Angle (deg) between two 3D vectors."""
    c = float(u @ v) / (np.linalg.norm(u) * np.linalg.norm(v))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def point_inside(P: np.ndarray, pt: np.ndarray) -> bool:
    n = len(P)
    for k in range(n):
        e = P[(k + 1) % n] - P[k]
        w = pt - P[k]
        if e[0] * w[1] - e[1] * w[0] <= 0:
            return False
    return True


def polygon_centroid(P: np.ndarray) -> np.ndarray:
    x, y = P[:, 0], P[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    area = cr.sum() / 2
    return np.array([((x + x1) * cr).sum(), ((y + y1) * cr).sum()]) / (6 * area)


def poly_stats(Q: np.ndarray):
    """Side lengths and interior angles (deg) of a counter-clockwise polygon."""
    n = len(Q)
    sides = np.array([np.linalg.norm(Q[(i + 1) % n] - Q[i]) for i in range(n)])
    angles = np.degrees([interior_angle(Q, j) for j in range(n)])
    return sides, angles


# ------------------------------ angle sum repair -----------------------------
def polygon_gap_vec(sides, angles_deg):
    """Walk around the polygon with the measured sides and interior angles; return the vector from the start to where we end up (mm)."""
    sides = np.asarray(sides, float)
    n = len(sides)
    pos = np.zeros(2)
    heading = 0.0
    for i in range(n):
        pos = pos + sides[i] * np.array([math.cos(heading), math.sin(heading)])
        heading += math.pi - math.radians(angles_deg[(i + 1) % n])
    return pos


def polygon_gap(sides, angles_deg) -> float:
    """How far (mm) we end up from the start when walking around the polygon with the measured sides and angles."""
    return float(np.linalg.norm(polygon_gap_vec(sides, angles_deg)))


FIX_METHODS = ("closing", "closure", "blend", "side", "regular", "equal")


def fix_angle_sum(sides, angles_deg, method="closing"):
    """
    The interior angles of a hexagon must add up to 720 deg. If your measurements do not, the angles are corrected
    so that the NET change is exactly the missing (or surplus) amount - nothing more.
      closing : (default) the hexagon with YOUR side lengths closes exactly. The correction is spread over all
                angles, as small as possible, and an angle between SHORT sides (harder to measure) may change
                more. Some angles go up and some down; the net change is the difference to 720 deg
      closure : like closing, but every angle changes in the same direction (pure sharing of the difference);
                closes as well as that allows, which is often not exactly
    The other methods only share the difference (same direction for every angle):
      blend   : (default) every angle gets a share. It is larger for angles between SHORT sides (harder to
                measure) and for angles that are furthest on the wrong side of the ideal 120 deg
      side    : only the side lengths decide: angles between short sides get more
      regular : only the distance to 120 deg decides: angles furthest on the wrong side get more
      equal   : the same share for every angle
    """
    if method not in FIX_METHODS:
        raise ValueError(f"method must be one of {FIX_METHODS}")
    sides = np.asarray(sides, float)
    ang = np.asarray(angles_deg, float)
    n = len(ang)
    target = 180.0 * (n - 2)
    delta = target - float(ang.sum())                        # > 0: the angles are too small in total
    sgn = 1.0 if delta >= 0 else -1.0
    total = abs(delta)
    note = ""
    shares = np.zeros(n)
    signed = np.zeros(n)
    if method == "closing":
        from scipy.optimize import minimize
        lbar = (sides + np.roll(sides, 1)) / 2
        wgt = (lbar / lbar.mean()) ** 2                      # a bigger change is "dearer" at long sides

        def cons(d):
            return np.append(polygon_gap_vec(sides, ang + d), d.sum() - delta)
        best = None
        for d0 in (np.full(n, delta / n), np.zeros(n)):
            r = minimize(lambda d: float(np.sum(wgt * d * d)), d0, method="SLSQP",
                         constraints=[{"type": "eq", "fun": cons}], options={"ftol": 1e-14, "maxiter": 1000})
            if np.max(np.abs(cons(r.x))) < 1e-7 and (best is None or r.fun < best.fun):
                best = r
        if best is None:
            note = "These sides cannot be closed with small angle changes - check the measurements."
            signed = np.full(n, delta / n)
        else:
            signed = best.x
    elif total > 1e-9:
        side_w = 1.0 / (sides + np.roll(sides, 1))           # angle j sits between side j-1 and side j
        ideal = target / n
        dev = np.clip((ideal - ang) if delta > 0 else (ang - ideal), 0, None)
        if method == "equal":
            w = np.ones(n)
        elif method == "blend":
            w = side_w * (dev + 0.25 * dev.max() + 1e-3)
        elif method == "side":
            w = side_w
        elif method == "regular":
            w = dev
            if w.sum() < 1e-12:
                w = np.ones(n)
                note = "No angle is on the wrong side of the ideal angle, so every angle got an equal share."
        else:                                                # "closure": same direction only
            from scipy.optimize import minimize

            def gap2(sh):
                return polygon_gap(sides, ang + sgn * sh) ** 2
            starts = [np.full(n, total / n)] + [np.where(np.arange(n) == k, total, 0.0) for k in range(n)]
            best = None
            for s0 in starts:
                r = minimize(gap2, s0, method="SLSQP", bounds=[(0.0, total)] * n,
                             constraints=[{"type": "eq", "fun": lambda sh: sh.sum() - total}],
                             options={"ftol": 1e-14, "maxiter": 500})
                if best is None or r.fun < best.fun - 1e-12:
                    best = r
            w = np.clip(best.x, 0, None)
            if w.sum() < 1e-12:
                w = np.ones(n)
        signed = sgn * total * w / w.sum()
    new = ang + signed
    ideal = target / n
    return dict(angles=new, shares=signed, delta=delta, method=method, note=note,
                gap_before=polygon_gap(sides, ang), gap_after=polygon_gap(sides, new),
                dev_before=float(np.max(np.abs(ang - ideal))), dev_after=float(np.max(np.abs(new - ideal))))


# --------------------------- polygon from measurements -----------------------
def fit_polygon(sides, angles_deg, sig_len, sig_ang_deg):
    """
    n sides + n interior angles over-determine a polygon (3 redundant numbers),
    so we find the polygon that matches all measurements best (least squares).
    Returns the corner coordinates and the fitted sides / angles.
    """
    sides = np.asarray(sides, float)
    ang = np.radians(np.asarray(angles_deg, float))
    n = len(sides)
    if n < 3 or len(ang) != n:
        raise ValueError("need the same number (>=3) of sides and angles")

    # first guess: walk around using the sides and the turning angles
    pts = [np.zeros(2)]
    heading = 0.0
    for i in range(n - 1):
        pts.append(pts[-1] + sides[i] * np.array([math.cos(heading), math.sin(heading)]))
        heading += math.pi - ang[i + 1]
    P0 = np.array(pts)
    x0 = np.concatenate([[P0[1, 0]], P0[2:].ravel()])      # corner 0 = origin, corner 1 on x-axis

    def unpack(x):
        P = np.zeros((n, 2))
        P[1, 0] = x[0]
        P[2:, :] = x[1:].reshape(n - 2, 2)
        return P

    sa = math.radians(sig_ang_deg)

    def resid(x):
        P = unpack(x)
        r = [(np.linalg.norm(P[(i + 1) % n] - P[i]) - sides[i]) / sig_len for i in range(n)]
        r += [(interior_angle(P, j) - ang[j]) / sa for j in range(n)]
        return r

    sol = least_squares(resid, x0)
    P = unpack(sol.x)
    area2 = np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
    fitted_sides, fitted_angles = poly_stats(P)
    if area2 <= 0 or np.any(fitted_angles >= 180):
        raise ValueError("the measurements do not give a convex, counter-clockwise polygon "
                         "- check the corner numbering (counter-clockwise seen from above)")
    return P, fitted_sides, fitted_angles


def offset_polygon(P: np.ndarray, d) -> np.ndarray:
    """Move side i outward by d[i] (d may be one number for all sides)."""
    n = len(P)
    ds = np.broadcast_to(np.asarray(d, float), (n,))
    if np.all(np.abs(ds) < 1e-12):
        return P.copy()
    lines = []
    for i in range(n):
        e = P[(i + 1) % n] - P[i]
        e = e / np.linalg.norm(e)
        nu = np.array([e[1], -e[0]])                        # outward normal (CCW polygon)
        lines.append((P[i] + ds[i] * nu, e))
    Q = np.zeros_like(P)
    for j in range(n):
        p1, d1 = lines[j - 1]
        p2, d2 = lines[j]
        t, _ = np.linalg.solve(np.array([d1, -d2]).T, p2 - p1)
        Q[j] = p1 + t * d1
    return Q


def resolve_apex(spec, P_base: np.ndarray) -> np.ndarray:
    if isinstance(spec, str):
        if spec != "centroid":
            raise ValueError('APEX string must be "centroid"')
        return polygon_centroid(P_base)
    if isinstance(spec, dict) and "from_corners" in spec:
        (i, di), (j, dj) = spec["from_corners"]
        c0, c1 = P_base[i], P_base[j]
        d = np.linalg.norm(c1 - c0)
        a = (di ** 2 - dj ** 2 + d ** 2) / (2 * d)
        h2 = di ** 2 - a ** 2
        if h2 < 0:
            raise ValueError("the two apex distances cannot both be true (circles do not meet)")
        m = c0 + a * (c1 - c0) / d
        perp = np.array([-(c1 - c0)[1], (c1 - c0)[0]]) / d
        cands = [m + math.sqrt(h2) * perp, m - math.sqrt(h2) * perp]
        inside = [c for c in cands if point_inside(P_base, c)]
        if not inside:
            raise ValueError("apex position from corner distances falls outside the hexagon")
        cen = polygon_centroid(P_base)
        return min(inside, key=lambda c: np.linalg.norm(c - cen))
    return np.asarray(spec, float)


# ------------------------------ spine pyramid --------------------------------
def face_normals(P: np.ndarray, A: np.ndarray) -> np.ndarray:
    n = len(P)
    out = []
    for i in range(n):
        p = np.append(P[i], 0.0)
        q = np.append(P[(i + 1) % n], 0.0)
        v = np.cross(q - p, A - p)
        out.append(v / np.linalg.norm(v))
    return np.array(out)                                    # outward + upward


def dihedral_deg(N: np.ndarray) -> np.ndarray:
    """Interior dihedral at hip j = between face j-1 and face j."""
    n = len(N)
    return np.array([180.0 - math.degrees(math.acos(max(-1, min(1, float(N[j - 1] @ N[j])))))
                     for j in range(n)])


def pitch_deg(N: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip(N[:, 2], -1, 1)))


def _metric(P, axy, H, drive, ref):
    N = face_normals(P, np.array([axy[0], axy[1], H]))
    vals = dihedral_deg(N) if drive == "dihedral" else pitch_deg(N)
    return float(vals.mean()) if ref == "mean" else float(vals[ref])


def solve_height(P, axy, drive, value, ref):
    """Find the spine-apex height H that gives the requested dihedral / pitch."""
    if drive == "height":
        return float(value), []
    if drive not in ("dihedral", "pitch"):
        raise ValueError('DRIVE must be "height", "dihedral" or "pitch"')
    scale = float(np.ptp(P, axis=0).max())
    Hs = np.geomspace(1e-3 * scale, 50 * scale, 3000)
    f = np.array([_metric(P, axy, H, drive, ref) - value for H in Hs])
    roots = []
    for k in range(len(Hs) - 1):
        if f[k] == 0:
            roots.append(Hs[k])
        elif f[k] * f[k + 1] < 0:
            lo, hi, flo = Hs[k], Hs[k + 1], f[k]
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                fm = _metric(P, axy, mid, drive, ref) - value
                if fm * flo <= 0:
                    hi = mid
                else:
                    lo, flo = mid, fm
            roots.append(0.5 * (lo + hi))
    if not roots:
        lo_v, hi_v = f.min() + value, f.max() + value
        raise ValueError(f"a {drive} of {value:.2f} deg cannot be reached with this hexagon/apex "
                         f"position; achievable range is about {lo_v:.1f} .. {hi_v:.1f} deg")
    warn = []
    if len(roots) > 1:
        warn.append(f"{len(roots)} heights give this {drive} ({', '.join(f'{r:.1f}' for r in roots)} mm); "
                    f"using the lowest")
    return float(roots[0]), warn


class Roof:
    """The SPINE pyramid: beam tips P (z=0) and the spine apex A above the central beam."""

    def __init__(self, P_base, P, axy, H, fit_sides, fit_angles, warnings):
        self.P_base, self.P, self.axy, self.H = P_base, P, axy, H
        self.fit_sides, self.fit_angles, self.warnings = fit_sides, fit_angles, list(warnings)
        n = self.n = len(P)
        self.A = np.array([axy[0], axy[1], H])
        self.P3 = np.column_stack([P, np.zeros(n)])
        self.N = face_normals(P, self.A)
        self.dihedral = dihedral_deg(self.N)                 # per hip (corner j)
        self.pitch = pitch_deg(self.N)                       # per face (side i)
        self.r = np.linalg.norm(P - axy, axis=1)             # plan distance tip -> beam axis
        self.hip_len = np.sqrt(self.r ** 2 + H ** 2)         # spine length tip -> spine apex
        self.hip_elev = np.degrees(np.arctan2(H, self.r))


def build_roof(sides, angles_deg, apex="centroid", drive="height", value=100.0, ref=0,
               sig_len=1.0, sig_ang_deg=1.0) -> Roof:
    """The beam tips rest on the corners of the measured hexagon (top of the walls)."""
    P_base, fs, fa = fit_polygon(sides, angles_deg, sig_len, sig_ang_deg)
    axy = resolve_apex(apex, P_base)
    if not point_inside(P_base, axy):
        raise ValueError("the apex (central beam) must lie inside the hexagon")
    H, warn = solve_height(P_base, axy, drive, value, ref)
    if H <= 0:
        raise ValueError("apex height must be positive")
    return Roof(P_base, P_base.copy(), axy, H, fs, fa, warn)


# ------------------------------ roof surface ---------------------------------
class Surface:
    """
    The roof surface = cut faces of the hip beams = spine-face planes moved outward by the
    beam thickness. Everything the slats need (hips, eave, slat ends) comes from the six planes.
    """

    def __init__(self, roof: Roof, beam_side: float, eave_z: float = 0.0):
        self.roof, self.beam_side = roof, beam_side
        n, N = roof.n, roof.N
        c = beam_side / math.sqrt(2)                         # half diagonal of the square
        phi = np.radians((180 - roof.dihedral) / 2)          # cut tilt of beam j (per hip)
        self.c = c
        self.phi_deg = np.degrees(phi)
        self.peak = c * np.tan(phi)                          # ridge height above the L-R diagonal
        self.diag = c + self.peak                            # REMAINING vertical diagonal D
        self.t_beam = c * (np.sin(phi) + np.cos(phi))        # bottom tip -> cut plane (perpendicular)
        self.t = np.array([0.5 * (self.t_beam[i] + self.t_beam[(i + 1) % n]) for i in range(n)])
        self.t_mismatch = np.array([abs(self.t_beam[i] - self.t_beam[(i + 1) % n]) for i in range(n)])
        self.d = np.array([N[i] @ roof.P3[i] + self.t[i] for i in range(n)])   # plane i: N[i].x = d[i]
        self.sin_pitch = np.sqrt(1 - N[:, 2] ** 2)
        self.cos_pitch = N[:, 2]

        self.top = np.array([self.top_vertex(i) for i in range(n)])             # top vertex of each face
        self.hipdir = []
        for j in range(n):
            u = np.cross(N[j - 1], N[j])
            u = u / np.linalg.norm(u)
            self.hipdir.append(u if u[2] > 0 else -u)
        self.ridge_elev = np.degrees([math.asin(max(-1, min(1, u[2]))) for u in self.hipdir])
        self._set_eave(eave_z)

    def _set_eave(self, z):
        """The roof (planes, hips) is fixed; z is the level where the beams and tiles END at the bottom."""
        roof, n = self.roof, self.roof.n
        self.eave_z = float(z)
        self.overlap = max(0.0, -self.eave_z)                # how far the roof hangs below the top of the walls
        self.eave = np.array([self.hip_point(j, z) for j in range(n)])         # roof corners at the lowest level
        self.beta, self.gamma = [], []
        for i in range(n):
            e = self.eave[(i + 1) % n] - self.eave[i]
            e = e / np.linalg.norm(e)
            self.beta.append(angle3(e, self.hipdir[i]))
            self.gamma.append(angle3(-e, self.hipdir[(i + 1) % n]))
        self.eave_len = np.array([np.linalg.norm(self.eave[(i + 1) % n] - self.eave[i]) for i in range(n)])
        self.slope_len = (self.top[:, 2] - z) / self.sin_pitch  # lowest edge -> face top, along the slope
        # overhang on the ground: plan distance from measured side i to the roof's lowest edge i
        Pb = roof.P_base
        self.overhang_side = np.zeros(n)
        for i in range(n):
            e = Pb[(i + 1) % n] - Pb[i]
            e = e / np.linalg.norm(e)
            nu = np.array([e[1], -e[0]])
            self.overhang_side[i] = float(nu @ (self.eave[i][:2] - Pb[i]))

    def apply_overhang(self, mode, value):
        """
        Let the beams run on below the top of the walls. mode "horizontal": value = overhang on the ground (mm,
        mean over the six sides); mode "vertical": value = mm the roof hangs below the top of the walls.
        Returns a list of warnings. The top of the roof does not move.
        """
        warnings = []
        a = float(np.mean(self.t / self.sin_pitch))            # overhang already there at wall-top level (beam thickness)
        b = float(np.mean(self.cos_pitch / self.sin_pitch))    # extra overhang per mm of hanging down
        if mode == "vertical":
            v = float(value)
        elif mode == "horizontal":
            v = (float(value) - a) / b
            if v < 0:
                warnings.append(f"An overhang of {value:g} mm is less than this beam allows: with its tip on the wall "
                                f"corner it already projects {a:.1f} mm. Using that minimum.")
                v = 0.0
        else:
            raise ValueError('OVERHANG_MODE must be "horizontal" or "vertical"')
        if v < 0:
            raise ValueError("the overlap with the walls cannot be negative")
        self._set_eave(-v)
        return warnings

    def hip_point(self, j, z, h=0.0):
        """Point on the roof hip j (planes j-1 and j, both moved outward by h) at height z."""
        N, d = self.roof.N, self.d
        return np.linalg.solve(np.array([N[j - 1], N[j], [0, 0, 1.0]]), [d[j - 1] + h, d[j] + h, z])

    def top_vertex(self, i, h=0.0):
        N, d, n = self.roof.N, self.d, self.roof.n
        return np.linalg.solve(np.array([N[i - 1], N[i], N[(i + 1) % n]]),
                               [d[i - 1] + h, d[i] + h, d[(i + 1) % n] + h])

    def edge_at(self, i, z, h=0.0):
        """Left and right end of the horizontal line at height z on face i (planes moved outward by h)."""
        return self.hip_point(i, z, h), self.hip_point((i + 1) % self.roof.n, z, h)


def disc_hexagons(roof: Roof, surf: Surface, z: float):
    """
    Plan-view hexagons at disc height z:
      spine = where the beams' bottom-tip lines cross that height
      ridge = where the beams' top edges (the roof hips) cross that height
    The beam body fills the radial gap between the two.
    """
    if not 0 < z < roof.H:
        raise ValueError(f"DISC_HEIGHT must be between 0 and the spine apex height H = {roof.H:.1f} mm")
    f = 1 - z / roof.H
    spine = roof.axy + (roof.P - roof.axy) * f
    ridge = np.array([surf.hip_point(j, z)[:2] for j in range(roof.n)])
    return spine, ridge


# ------------------------------ cut lists ------------------------------------
STACKINGS = ("shingle", "cumulative", "flat")


def tile_offsets(stacking: str, k: int, t: float):
    """Height of the tile's UNDERSIDE above the beam surface (normal to it) at its lower / upper edge."""
    if stacking == "flat":
        return 0.0, 0.0
    if stacking == "cumulative":
        return k * t, k * t
    if stacking == "shingle":
        return (0.0, 0.0) if k == 0 else (t, 0.0)
    raise ValueError(f"TILE_STACKING must be one of {STACKINGS}")


def slat_table(surf: Surface, width: float, overlap: float, top_below_apex: float = 0.0,
               thickness: float = 0.0, stacking: str = "shingle"):
    """
    One row per roofing tile. Tiles overlap (OVERLAP_ROOFING_TILES) and have a thickness, so they stand
    off the beams; the rows are computed on the raised surfaces, not on the beams.
      long / short            : parallel edges of the OUTER (visible) surface; long = lower edge
      long_under / short_under: the same edges on the underside (shorter, because of the mitre bevel)
      miter_*                 : end-cut angle measured from a SQUARE cut (in the plane of the tile)
      bevel_*                 : saw-blade tilt if the ends are mitred onto the neighbouring face
                                (outer surface = long side of the cut); ignore for a butt joint
      lift / tilt             : height of the tile's lower edge above the beams / tilt of the tile
      *_l / *_r               : left / right end seen from outside the roof
    """
    roof = surf.roof
    adv = width - overlap
    if adv <= 0:
        raise ValueError("SLAT_WIDTH must be larger than the tile overlap")
    if stacking not in STACKINGS:
        raise ValueError(f"TILE_STACKING must be one of {STACKINGS}")
    z_stop = surf.top[:, 2].min() - top_below_apex
    if z_stop <= 0:
        raise ValueError("SLAT_TOP_BELOW_APEX is too large")
    rows = []
    for i in range(roof.n):
        sp, cs = surf.sin_pitch[i], roof.N[i, 2]             # sin / cos of the face pitch
        k = 0
        while True:
            h_lo, h_hi = tile_offsets(stacking, k, thickness)
            g0 = k * adv                                     # along-slope position of the lower edge
            g1_max = (z_stop - surf.eave_z - h_hi * cs) / sp
            g1 = min(g0 + width, g1_max)
            if g1 <= g0 + 1e-6:
                break                                        # no room left under the stop height
            z_lo, z_hi = surf.eave_z + g0 * sp + h_lo * cs, surf.eave_z + g1 * sp + h_hi * cs
            la, lb = surf.edge_at(i, z_lo, h_lo + thickness)
            ua, ub = surf.edge_at(i, z_hi, h_hi + thickness)
            la_u, lb_u = surf.edge_at(i, z_lo, h_lo)
            ua_u, ub_u = surf.edge_at(i, z_hi, h_hi)
            rows.append(dict(
                face=i, course=k + 1, s_from=g0, width=g1 - g0,
                height_from=z_lo, height_to=z_hi,
                long=float(np.linalg.norm(lb - la)), short=float(np.linalg.norm(ub - ua)),
                long_under=float(np.linalg.norm(lb_u - la_u)), short_under=float(np.linalg.norm(ub_u - ua_u)),
                miter_l=90 - surf.beta[i], miter_r=90 - surf.gamma[i],
                bevel_l=(180 - roof.dihedral[i]) / 2,
                bevel_r=(180 - roof.dihedral[(i + 1) % roof.n]) / 2,
                lift=h_lo, tilt=math.degrees(math.atan2(h_lo - h_hi, g1 - g0))))
            if g1 >= g1_max - 1e-9:
                break
            k += 1
    return rows


def hip_table(roof: Roof, surf: Surface, disc_height: float):
    rows = []
    v = surf.overlap                                         # how far the beams hang below the top of the walls
    for j in range(roof.n):
        vec = roof.P[j] - roof.axy
        u = roof.P_base[j] - roof.axy
        u = u / np.linalg.norm(u)                            # plan direction axis -> wall corner
        spine_end = roof.P3[j] + (roof.P3[j] - roof.A) * (v / roof.H)    # bottom-tip line continued down to the lowest level
        shift_tip = float((spine_end[:2] - roof.P_base[j]) @ u)
        shift_roof = float((surf.eave[j][:2] - roof.P_base[j]) @ u)
        ridge_pt = surf.hip_point(j, disc_height)
        rows.append(dict(
            corner=j,
            length=float(np.linalg.norm(ridge_pt - surf.eave[j])),
            elevation=roof.hip_elev[j], seat_cut=90 - roof.hip_elev[j], plumb_cut=roof.hip_elev[j],
            dihedral=roof.dihedral[j], cut_tilt=surf.phi_deg[j],
            peak_above_diag=surf.peak[j], remaining_diag=surf.diag[j],
            tip_to_cut_plane=surf.t_beam[j],
            tip_shift_plan=shift_tip, roof_edge_shift_plan=shift_roof,
            extra_len_ridge=v / math.sin(math.radians(surf.ridge_elev[j])),
            azimuth=math.degrees(math.atan2(vec[1], vec[0])) % 360))
    return rows


# ------------------------------ flat templates -------------------------------
def _cross2(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _rot(v, a):
    c, s = math.cos(a), math.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def face_templates(surf: Surface, slat_rows=None, cut_height=None, offset=0.0):
    """
    Every roof face as a flat piece (for cardboard test pieces).
    Seen from outside: A = lower left (eave, hip i), B = lower right (eave, hip i+1).
    The face is a triangle (C = top of the roof) or, if cut_height is given, a trapezoid (C, D on the hips).
    Coordinates: A = (0, 0), x along the lower edge, y up the slope. All lengths are true lengths in mm.
    """
    roof = surf.roof
    n = roof.n
    out = []
    for i in range(n):
        a = surf.hip_point(i, surf.eave_z, offset)
        b = surf.hip_point((i + 1) % n, surf.eave_z, offset)
        e = (b - a) / np.linalg.norm(b - a)
        g = np.cross(roof.N[i], e)
        g = g / np.linalg.norm(g)                            # steepest ascent within the face
        top = surf.top_vertex(i, offset)
        truncated = cut_height is not None and 0 < cut_height < top[2]
        if truncated:
            c = surf.hip_point((i + 1) % n, cut_height, offset)
            d = surf.hip_point(i, cut_height, offset)
            P3 = [a, b, c, d]
            letters = ["A", "B", "C", "D"]
            desc = [f"eave, hip {i}", f"eave, hip {(i + 1) % n}", f"cut, hip {(i + 1) % n}", f"cut, hip {i}"]
            side_names = ["AB", "BC", "CD", "DA"]
        else:
            P3 = [a, b, top]
            letters = ["A", "B", "C"]
            desc = [f"eave, hip {i}", f"eave, hip {(i + 1) % n}", "top of the roof"]
            side_names = ["AB", "BC", "CA"]

        def to2(p):
            return np.array([float((p - a) @ e), float((p - a) @ g)])
        V = np.array([to2(p) for p in P3])
        V[np.abs(V) < 1e-9] = 0.0
        sides, angles = poly_stats(V)
        lines = []                                           # tile edges, drawn as thin guide lines
        sp = surf.sin_pitch[i]
        top_z = cut_height if truncated else top[2]
        for r in (slat_rows or []):
            if r["face"] == i and r["course"] > 1:
                z = surf.eave_z + r["s_from"] * sp
                if surf.eave_z < z < top_z:
                    p, q = surf.edge_at(i, z, offset)
                    lines.append((to2(p), to2(q)))
        out.append(dict(face=i, V=V, P3=P3, letters=letters, desc=desc, side_names=side_names, sides=sides,
                        angles=angles, lines=lines, truncated=truncated, offset=offset,
                        cut_height=cut_height if truncated else None, pitch=float(roof.pitch[i])))
    return out


def disc_template(roof: Roof, surf: Surface, z: float, leg: float = 10.0, notch_angle: float = 90.0,
                  dowel_diameter: float = 0.0):
    """
    The notched disc on the central beam, as a flat piece (all coordinates relative to the beam axis).
    Each hip beam rests with its bottom tip in a V-shaped incut of notch_angle (90 deg), pointing along the
    line from the beam axis to the hip. The incut apex sits where the beam's bottom-tip line crosses the disc
    height; both sides of the incut are `leg` mm long. The outline therefore follows the real hip positions
    (a regular hexagon only when the roof is regular).
    """
    spine, _ = disc_hexagons(roof, surf, z)
    n = roof.n
    A = spine - roof.axy                                     # incut apexes
    U = A / np.linalg.norm(A, axis=1)[:, None]               # radial directions
    half = math.radians(notch_angle / 2)
    _, alpha = poly_stats(A)                                 # corner angles of the apex hexagon (deg)
    d = np.array([leg * math.sin(math.pi - half - math.radians(al) / 2) / math.sin(math.radians(al) / 2)
                  for al in alpha])                          # first guess: depth of the incut apex

    def hits(C):
        tn, tp = np.zeros(n), np.zeros(n)
        dn, dp = [], []
        for j in range(n):
            dirn, dirp = _rot(U[j], +half), _rot(U[j], -half)
            en, ep = C[(j + 1) % n] - C[j], C[j] - C[j - 1]
            tn[j] = _cross2(C[j] - A[j], en) / _cross2(dirn, en)
            tp[j] = _cross2(C[j] - A[j], ep) / _cross2(dirp, ep)
            dn.append(dirn)
            dp.append(dirp)
        return tn, tp, dn, dp

    for _ in range(100):
        C = A + d[:, None] * U
        tn, tp, dn, dp = hits(C)
        d_new = d * leg / (0.5 * (tn + tp))
        done = np.max(np.abs(d_new - d)) < 1e-10
        d = d_new
        if done:
            break
    C = A + d[:, None] * U
    tn, tp, dn, dp = hits(C)
    En = np.array([A[j] + tn[j] * dn[j] for j in range(n)])  # where the incut meets the side towards corner j+1
    Ep = np.array([A[j] + tp[j] * dp[j] for j in range(n)])  # ... towards corner j-1
    outline = np.array([pt for j in range(n) for pt in (Ep[j], A[j], En[j])])
    straight = np.array([np.linalg.norm(Ep[(j + 1) % n] - En[j]) for j in range(n)])
    c_sides, c_angles = poly_stats(C)
    return dict(z=z, leg=leg, notch_angle=notch_angle, dowel=dowel_diameter, apex=A, corners=C, depth=d,
                En=En, Ep=Ep, leg_next=tn, leg_prev=tp, outline=outline, straight=straight,
                corner_sides=c_sides, corner_angles=c_angles, apex_radius=np.linalg.norm(A, axis=1),
                opening=np.array([np.linalg.norm(En[j] - Ep[j]) for j in range(n)]),
                extent=np.ptp(outline, axis=0))


# ------------------------- drawing of the templates --------------------------
def _dim_labels(ax, V, side_text, vertex_text, fs, side_off=5.0, vert_off=8.0):
    n = len(V)
    cen = polygon_centroid(V)
    for k in range(n):
        p, q = V[k], V[(k + 1) % n]
        e = q - p
        L = np.linalg.norm(e)
        nu = np.array([e[1], -e[0]]) / L                     # outward (counter-clockwise polygon)
        ang = math.degrees(math.atan2(e[1], e[0]))
        if ang > 90 or ang <= -90:
            ang += 180
        m = 0.5 * (p + q) + nu * side_off
        ax.text(m[0], m[1], side_text[k], rotation=ang, rotation_mode="anchor", ha="center", va="center",
                fontsize=fs, color="navy")
    for k in range(n):
        o = V[k] - cen
        o = o / np.linalg.norm(o)
        t = V[k] + o * vert_off
        ax.text(t[0], t[1], vertex_text[k], ha="center", va="center", fontsize=fs, weight="bold")


def draw_face(ax, f, origin=(0.0, 0.0), fs=8):
    o = np.asarray(origin, float)
    V = f["V"] + o
    ax.fill(V[:, 0], V[:, 1], color="#f3e3c3", alpha=0.7, zorder=1)
    Vc = np.vstack([V, V[:1]])
    ax.plot(Vc[:, 0], Vc[:, 1], "k-", lw=1.4, zorder=3)
    for p, q in f["lines"]:
        ax.plot([p[0] + o[0], q[0] + o[0]], [p[1] + o[1], q[1] + o[1]], color="saddlebrown", lw=0.5, ls="--",
                zorder=2)
    _dim_labels(ax, V, [f"{nm} {L:.1f}" for nm, L in zip(f["side_names"], f["sides"])],
                [f"{nm}\n{a:.1f}\u00b0" for nm, a in zip(f["letters"], f["angles"])], fs)
    ax.set_aspect("equal")


def draw_disc(ax, d, origin=(0.0, 0.0), fs=8):
    from matplotlib.patches import Circle
    o = np.asarray(origin, float)
    n = len(d["apex"])
    out = d["outline"] + o
    ax.fill(out[:, 0], out[:, 1], color="#f3e3c3", alpha=0.7, zorder=1)
    oc = np.vstack([out, out[:1]])
    ax.plot(oc[:, 0], oc[:, 1], "k-", lw=1.4, zorder=3)
    Cc = np.vstack([d["corners"], d["corners"][:1]]) + o
    ax.plot(Cc[:, 0], Cc[:, 1], color="grey", lw=0.5, ls=":", zorder=2)
    if d["dowel"] > 0:
        ax.add_patch(Circle(o, d["dowel"] / 2, fill=False, lw=1.2, color="k", zorder=3))
    ax.plot([o[0] - 8, o[0] + 8], [o[1], o[1]], "k-", lw=0.6)
    ax.plot([o[0], o[0]], [o[1] - 8, o[1] + 8], "k-", lw=0.6)
    A = d["apex"] + o
    ax.plot(A[:, 0], A[:, 1], ".", color="firebrick", ms=4, zorder=4)
    for j in range(n):                                       # straight edges between the incuts
        p, q = d["En"][j] + o, d["Ep"][(j + 1) % n] + o
        e = q - p
        nu = np.array([e[1], -e[0]]) / np.linalg.norm(e)
        ang = math.degrees(math.atan2(e[1], e[0]))
        if ang > 90 or ang <= -90:
            ang += 180
        m = 0.5 * (p + q) + nu * 4.5
        ax.text(m[0], m[1], f"{d['straight'][j]:.1f}", rotation=ang, rotation_mode="anchor", ha="center",
                va="center", fontsize=fs, color="navy")
    for j in range(n):                                       # incut labels
        u = d["corners"][j] / np.linalg.norm(d["corners"][j])
        t = d["corners"][j] + u * 11 + o
        ax.text(t[0], t[1], f"hip {j}\n{d['leg_prev'][j]:.1f} / {d['leg_next'][j]:.1f}", ha="center",
                va="center", fontsize=fs - 1, weight="bold")
    ax.set_aspect("equal")


def _page_for(w, h):
    for name, pw, ph in (("A4", 210, 297), ("A4 landscape", 297, 210), ("A3", 297, 420), ("A3 landscape", 420, 297)):
        if w <= pw - 30 and h <= ph - 60:
            return name, pw, ph, True
    return "A3 landscape", 420, 297, False


def export_templates_pdf(path, faces, disc, info=""):
    """One page per piece (disc first, then the six faces), true size: print at 100 % / 'actual size'."""
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure
    path = output_path(path)
    notes = []
    pieces = ([("Notched disc", disc, None)] if disc is not None else []) + \
             [(f"Roof face {f['face']} (side {f['face']})", None, f) for f in faces]
    with PdfPages(path) as pdf:
        for title, dsc, face in pieces:
            pts = dsc["outline"] if dsc is not None else face["V"]
            lo, hi = pts.min(axis=0) - 12, pts.max(axis=0) + 12      # room for the labels
            w, h = hi - lo
            name, pw, ph, fits = _page_for(w, h)
            if not fits:
                notes.append(f"{title}: does not fit an A3 page ({w:.0f} x {h:.0f} mm) - print it in pieces")
            fig = Figure(figsize=(pw / 25.4, ph / 25.4))
            ax = fig.add_axes([0, 0, 1, 1])
            ax.set_xlim(0, pw)
            ax.set_ylim(0, ph)
            ax.axis("off")
            origin = np.array([(pw - w) / 2, 22 + (ph - 60 - h) / 2]) - lo
            if dsc is not None:
                draw_disc(ax, dsc, origin)
            else:
                draw_face(ax, face, origin)
            ax.set_xlim(0, pw)
            ax.set_ylim(0, ph)
            ax.text(12, ph - 14, f"{title} - template, TRUE SIZE 1:1", fontsize=13, weight="bold", va="top")
            if dsc is not None:
                sub = (f"disc height {dsc['z']:.1f} mm above the roof start; hole = dowel {dsc['dowel']:.1f} mm;"
                       f" 90\u00b0 incuts, sides {dsc['leg']:.1f} mm; cross = beam axis")
            else:
                sub = ("A = lower left, B = lower right (seen from outside), numbers on the edges are lengths in mm,"
                       " angles in degrees." + (f" Cut off at {face['cut_height']:.0f} mm." if face["truncated"] else ""))
            ax.text(12, ph - 24, sub, fontsize=7.5, va="top", color="#333333")
            if info:
                ax.text(12, ph - 31, info, fontsize=7, va="top", color="#555555")
            ax.plot([12, 112], [10, 10], "k-", lw=1)
            for k in range(11):
                ax.plot([12 + 10 * k] * 2, [10, 12 if k % 5 else 13], "k-", lw=0.8)
            ax.text(12, 5.5, "100 mm - print at 100 % (actual size, no 'fit to page') and check this bar with a ruler",
                    fontsize=7, va="center")
            pdf.savefig(fig)
    return notes


# ------------------------------- reporting -----------------------------------
def print_report(roof, surf, sides_in, angles_in, drive, value, ref, slat_rows, width, overlap,
                 disc_height, bungalow_height, overhang, thickness=0.0, stacking="shingle",
                 faces=None, disc=None, overhang_mode="horizontal"):
    n = roof.n
    line = "=" * 78
    hips = hip_table(roof, surf, disc_height)
    print(line)
    print("MEASUREMENT FIT   (n sides + n angles are redundant -> best-fit hexagon)")
    print(line)
    print(" side   measured   fitted    diff  |  corner  measured   fitted    diff")
    for i in range(n):
        print(f"  {i}    {sides_in[i]:8.2f} {roof.fit_sides[i]:8.2f} {roof.fit_sides[i]-sides_in[i]:+7.2f}  |"
              f"    {i}     {angles_in[i]:7.2f}  {roof.fit_angles[i]:7.2f} {roof.fit_angles[i]-angles_in[i]:+7.2f}")
    print(f" sum of measured angles = {sum(angles_in):.2f} deg (must be {180*(n-2)})")
    worst_l = np.max(np.abs(roof.fit_sides - sides_in))
    worst_a = np.max(np.abs(roof.fit_angles - angles_in))
    if worst_l > 2 * SIGMA_LEN_MM or worst_a > 2 * SIGMA_ANG_DEG:
        print(" !! The measurements contradict each other by more than the tolerance.")
        print("    Re-measure the rows with the biggest 'diff'.")
    print()

    print(line)
    print("ROOF ANGLES")
    print(line)
    print(f" central beam in plan  : x = {roof.axy[0]:.1f}, y = {roof.axy[1]:.1f} mm  (corner 0 = origin)")
    ref_txt = "mean of all" if ref == "mean" else f"#{ref}"
    print(f" you drove             : {drive} = {value}" + (f" ({ref_txt})" if drive != "height" else ""))
    print(f" pitch (roof to baseplate): mean {roof.pitch.mean():.2f} deg   per face "
          f"{np.array2string(roof.pitch, precision=2)}")
    print(f" dihedral between faces   : mean {roof.dihedral.mean():.2f} deg   per hip  "
          f"{np.array2string(roof.dihedral, precision=2)}")
    print(f" spine apex height H      : {roof.H:.2f} mm above the roof start (virtual point)")
    for w in roof.warnings:
        print(" !!", w)
    print()

    print(line)
    print(f"HIP BEAM CROSS-SECTION   square {surf.beam_side:.1f} mm on its corner; cuts end at the side corners")
    print(line)
    print(" hip  cut-tilt  ridge above   remaining   bottom-tip -> ")
    print("      [deg]     L-R diag[mm]  diagonal D  cut plane [mm]")
    for j in range(n):
        print(f"  {j}   {surf.phi_deg[j]:6.2f}    {surf.peak[j]:8.3f}     {surf.diag[j]:8.3f}     {surf.t_beam[j]:8.3f}")
    print(" D = a/sqrt2 * (1 + tan(cut-tilt));  at 135 deg dihedral D equals the side length a.")
    print(f" neighbouring beams disagree about their shared face by at most {surf.t_mismatch.max():.3f} mm "
          f"(the mean is used).")
    print()

    print(line)
    given = (f"you gave {overhang:.1f} mm on the ground" if overhang_mode == "horizontal"
             else f"you gave {overhang:.1f} mm overlap with the walls")
    v = surf.overlap
    print(f"OVERHANG AND BEAM LENGTH   ({given})")
    print(line)
    print(" The beams rest with their bottom tip on the top corner of the wall and run on downwards past it.")
    print(f" The top of the roof stays where it is. The lowest edge of the roof hangs {v:.1f} mm below the top of the walls")
    print(f" (vertical overlap with the walls; the bungalow wall is {bungalow_height:.1f} mm high).")
    if v > bungalow_height:
        print(" !! The roof hangs lower than the bottom of the bungalow.")
    print(" Overhang on the ground (plan view, perpendicular to each wall):")
    print("   side " + "  ".join(f"{i:6d}" for i in range(n)))
    print("   [mm] " + "  ".join(f"{x:6.1f}" for x in surf.overhang_side))
    print(" Along each corner diagonal (plan view, + = outside the wall corner):")
    print(" corner   beam end   roof edge   beam part below the top of the wall (along the beam)")
    for h in hips:
        print(f"   {h['corner']}     {h['tip_shift_plan']:+7.1f}   {h['roof_edge_shift_plan']:+7.1f}"
              f"            {h['extra_len_ridge']:+7.1f} mm")
    print(" beam end = bottom-tip line of the beam at the lowest level; roof edge = top edge of the beam there.")
    print()

    print(line)
    print("ROOF SURFACE FACES   (the surface the slats lie on)")
    print(line)
    print(" face  eave-len  slope-len(to top)  pitch   angle L / R    top-vertex height")
    for i in range(n):
        print(f"   {i}   {surf.eave_len[i]:8.2f}  {surf.slope_len[i]:10.2f}      {roof.pitch[i]:6.2f}  "
              f"{surf.beta[i]:6.2f}/{surf.gamma[i]:6.2f}      {surf.top[i][2]:8.2f}")
    spread = surf.top[:, 2].max() - surf.top[:, 2].min()
    print(f" the six face tops differ in height by {spread:.2f} mm (0 for a regular roof)")
    print()

    print(line)
    print("HIP BEAMS  (stock cut list; hip j sits on corner j)")
    print(line)
    print(" hip   length   elevation   level cut (from square)   plumb cut (from square)   azimuth (plan)")
    for h in hips:
        print(f"  {h['corner']}   {h['length']:8.2f}   {h['elevation']:7.2f}        {h['seat_cut']:7.2f}"
              f"                  {h['plumb_cut']:7.2f}              {h['azimuth']:8.2f}")
    print(f" Length = along the beam from its lowest end ({surf.overlap:.1f} mm below the top of the walls) up to disc height")
    print(f" ({disc_height:.0f} mm), with a LEVEL cut at both ends (all edges equally long). The lower end of the beam may")
    print(" instead get a vertical (plumb) cut, which looks neater against the wall: use the plumb angle then.")
    print(" The beam rests with its bottom tip on the top corner of the wall. If beams stick out a bit past the disc, add that.")
    print()

    spine, ridge = disc_hexagons(roof, surf, disc_height)
    print(line)
    print("NOTCHED DISC ON THE CENTRAL BEAM")
    print(line)
    print(f" height above the roof start             : {disc_height:8.1f} mm")
    print(f" height above the bottom of the bungalow : {bungalow_height + disc_height:8.1f} mm")
    print()
    for name, Q, text in (("INNER hexagon", spine, "where the beams' bottom-tip lines cross the disc height"),
                          ("OUTER hexagon", ridge, "where the beams' top edges cross the disc height")):
        s_, a_ = poly_stats(Q)
        print(f" {name}: {text}")
        print("   corner   x [mm]    y [mm]   (relative to the central beam axis)   side->next   angle")
        for j in range(n):
            v = Q[j] - roof.axy
            print(f"     {j}    {v[0]:8.2f}  {v[1]:8.2f}      distance {np.linalg.norm(v):6.2f}, "
                  f"azimuth {math.degrees(math.atan2(v[1], v[0])) % 360:6.1f}      {s_[j]:7.2f}    {a_[j]:7.2f}")
        print()
    print(" The beam body fills the radial gap between the inner and the outer hexagon, so cut the notches")
    print(" wide enough for the beam (diamond width = BEAM_SIDE x sqrt2) and deep enough for that gap.")
    print()

    print(line)
    print("HEIGHTS FROM THE BOTTOM OF THE BUNGALOW")
    print(line)
    b = bungalow_height
    print(f" roof start (top of the bungalow sticks) : {b:8.1f} mm")
    print(f" notched disc                            : {b + disc_height:8.1f} mm")
    print(f" spine apex (virtual point)              : {b + roof.H:8.1f} mm")
    print(f" roof surface top (lowest .. highest face): {b + surf.top[:, 2].min():8.1f} .. "
          f"{b + surf.top[:, 2].max():.1f} mm")
    print()

    print(line)
    print(f"ROOFING TILES  width {width} mm along the slope, overlap {overlap} mm, thickness {thickness} mm, "
          f"stacking '{stacking}'")
    print(line)
    print(" The tiles overlap, so they stand off the beams. All lengths are computed on the raised surfaces:")
    if stacking == "shingle":
        print("   shingle: the bottom tile lies flat on the beams, every other tile rests with its LOWER edge on the")
        print("   tile below (lifted by one thickness) and its upper edge on the roof.")
    elif stacking == "cumulative":
        print("   cumulative: every tile lies parallel on top of the tile below, so course k sits k thicknesses above the beams.")
    else:
        print("   flat: no stacking, every tile lies directly on the beams.")
    print(" long/short = parallel edges of the VISIBLE surface (long = lower); (u) = same edges on the underside.")
    print(" miter = end cut away from square. bevel = saw tilt if you MITRE the ends onto the neighbouring face.")
    print(" lift = height of the lower edge above the beams; tilt = how much the tile is tilted.")
    print(" face crs  from-eave width    long   short  long(u) short(u)  miter L/R    bevel L/R     lift  tilt")
    tot = 0.0
    per_face = {}
    for r in slat_rows:
        print(f"  {r['face']}   {r['course']:2d}   {r['s_from']:7.2f} {r['width']:6.2f} {r['long']:7.2f} {r['short']:7.2f}"
              f" {r['long_under']:7.2f} {r['short_under']:7.2f}  {r['miter_l']:5.2f}/{r['miter_r']:5.2f}  "
              f"{r['bevel_l']:5.2f}/{r['bevel_r']:5.2f}  {r['lift']:5.1f} {r['tilt']:5.1f}")
        tot += r["long"]
        per_face[r["face"]] = per_face.get(r["face"], 0) + 1
    print(f" tiles per face: " + ", ".join(f"{k}: {v}" for k, v in per_face.items())
          + f"   (total {sum(per_face.values())})")
    print(f" total length of the long edges: {tot/1000:.2f} m  (buy ~10-15 % extra)")
    print()

    if faces:
        print(line)
        print("ROOF FACES AS FLAT PIECES  (cardboard test pieces, true lengths in mm)")
        print(line)
        off = faces[0]["offset"]
        print(f" Surface: {'the beam cuts' if abs(off) < 1e-9 else f'{off:g} mm above the beam cuts'}."
              + (f" Faces end at {faces[0]['cut_height']:g} mm above the roof start." if faces[0]["truncated"]
                 else " Faces are full triangles up to the top of the roof."))
        print(" Seen from outside: A lower left, B lower right. x runs along the lower edge, y up the slope.")
        for f in faces:
            print(f" Face {f['face']} (side {f['face']}), pitch {f['pitch']:.2f} deg")
            print("   corner                  x [mm]    y [mm]    angle    side to next corner")
            for k, (nm, ds) in enumerate(zip(f["letters"], f["desc"])):
                print(f"   {nm}  {ds:20s} {f['V'][k][0]:8.2f}  {f['V'][k][1]:8.2f}  {f['angles'][k]:7.2f}"
                      f"    {f['side_names'][k]} = {f['sides'][k]:8.2f}")
        print()

    if disc:
        print(line)
        print("NOTCHED DISC AS A FLAT PIECE  (coordinates relative to the beam axis / hole centre, mm)")
        print(line)
        print(f" 90-degree incut at every corner, both sides {disc['leg']:.1f} mm; the beam's bottom tip lies in the")
        print(f" incut apex. Hole for the dowel: diameter {disc['dowel']:.1f} mm at (0, 0). Disc height {disc['z']:.1f} mm.")
        print(f" Overall size {disc['extent'][0]:.1f} x {disc['extent'][1]:.1f} mm.")
        print("   hip   incut apex (x, y)   dist.   hexagon corner (x, y)   dist.   incut sides   opening")
        for j in range(len(disc["apex"])):
            a, c = disc["apex"][j], disc["corners"][j]
            print(f"    {j}   ({a[0]:7.2f},{a[1]:7.2f})  {disc['apex_radius'][j]:6.2f}   ({c[0]:7.2f},{c[1]:7.2f})"
                  f"  {np.linalg.norm(c):6.2f}   {disc['leg_prev'][j]:5.2f}/{disc['leg_next'][j]:5.2f}   {disc['opening'][j]:6.2f}")
        print(" Straight edges between the incuts (from incut j to incut j+1): "
              + ", ".join(f"{v:.2f}" for v in disc["straight"]))
        print(" Corner-to-corner sides of the underlying hexagon: " + ", ".join(f"{v:.2f}" for v in disc["corner_sides"]))
        print(" Its corner angles: " + ", ".join(f"{v:.2f}" for v in disc["corner_angles"]))
        print()


def write_csv(prefix, slat_rows, hip_rows):
    prefix = output_path(prefix)
    for name, rows in (("slats", slat_rows), ("hips", hip_rows)):
        with open(f"{prefix}_{name}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for r in rows:
                w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"wrote {prefix}_slats.csv and {prefix}_hips.csv")


# ----------------------- the roof on top of the bungalow ---------------------
def _ray_range(poly, origin, direction):
    """Range of u for which origin + u*direction lies inside the convex polygon."""
    us = []
    n = len(poly)
    for k in range(n):
        p, q = poly[k], poly[(k + 1) % n]
        e = q - p
        den = _cross2(direction, e)
        if abs(den) < 1e-12:
            continue
        u = _cross2(p - origin, e) / den
        s = _cross2(p - origin, direction) / den
        if -1e-9 <= s <= 1 + 1e-9:
            us.append(u)
    return (min(us), max(us)) if us else (0.0, 0.0)


def _roof_z(surf: Surface, pt, h=0.0):
    N, d = surf.roof.N, surf.d
    return float(np.min((d + h - N[:, :2] @ pt) / N[:, 2]))


def _hip_detail(ax2, roof, surf, B, disc, disc_h, dowel_d, j):
    """Vertical section along hip beam j: the beam rests with its bottom tip on the wall corner and hangs on down."""
    from matplotlib.patches import Rectangle
    n = roof.n
    Pb, c = roof.P_base, roof.axy
    ud = (Pb[j] - c) / np.linalg.norm(Pb[j] - c)             # plan direction from the beam axis to the wall corner
    uw0, uw1 = _ray_range(Pb, c, ud)
    z0, H = surf.eave_z, roof.H
    zt = disc_h if disc_h is not None else 0.8 * H
    r = roof.r[j]
    wood, wood_dark = "#d9b77e", "#8a6a3b"

    def spine(z):
        return r * (1 - z / H), z

    def ridge(z):
        q = surf.hip_point(j, z)
        return float((q[:2] - c) @ ud), z
    ax2.add_patch(Rectangle((uw0, -B), uw1 - uw0, B, facecolor=wood, edgecolor=wood_dark, lw=1.2, zorder=1))
    zz = -15.0
    while zz > -B + 1:
        ax2.plot([uw0, uw1], [zz, zz], color=wood_dark, lw=0.5, zorder=1)
        zz -= 15.0
    top_axis = _roof_z(surf, c)
    if dowel_d > 0:
        ax2.add_patch(Rectangle((-dowel_d / 2, -B), dowel_d, B + top_axis + 8, facecolor="#6b3f1d", edgecolor="k",
                                lw=0.8, zorder=2))
    pts = [spine(z0), spine(zt), ridge(zt), ridge(z0)]
    ax2.add_patch(plt_polygon(pts, "#b5651d"))
    if disc is not None and disc_h is not None:
        d0, d1 = _ray_range(disc["corners"] + c, c, ud)
        ax2.add_patch(Rectangle((d0, disc_h - 2.5), d1 - d0, 5, facecolor="navy", alpha=0.85, zorder=5))
        ax2.text(d0 + 2, disc_h + 9, f"disc, {disc_h:.0f} mm", fontsize=7, va="center", color="navy",
                 bbox=dict(fc="white", ec="none", alpha=0.8, pad=1), zorder=6)
    ax2.axhline(0, color="limegreen", lw=0.8, ls="--", zorder=0)
    ax2.axhline(-B, color="grey", lw=0.8, zorder=0)
    ax2.plot([r], [0], "o", color="firebrick", ms=6, zorder=7)
    ax2.annotate("beam tip rests on\nthe top corner of the wall", xy=(r, 0), xytext=(r + 12, 78), fontsize=8,
                 color="firebrick", arrowprops=dict(arrowstyle="->", color="firebrick"), zorder=7)
    v = surf.overlap
    e0 = ridge(z0)[0]
    if v > 0.5:
        xv = max(e0, spine(z0)[0]) + 16
        ax2.plot([e0, xv + 3], [z0, z0], color="firebrick", lw=0.6, ls=":")
        ax2.plot([r, xv + 3], [0, 0], color="firebrick", lw=0.6, ls=":")
        ax2.annotate("", xy=(xv, z0), xytext=(xv, 0), arrowprops=dict(arrowstyle="<->", color="firebrick", lw=1.0), zorder=6)
        ax2.text(xv + 11, z0 / 2, f"{v:.1f} mm below the wall top", rotation=90, fontsize=8, color="firebrick",
                 va="center", ha="center", zorder=6, bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
    length = float(np.linalg.norm(surf.hip_point(j, zt) - surf.eave[j]))
    mid = ridge(0.5 * (zt + z0))
    ax2.text(mid[0] + 9, mid[1] + 4, f"beam {j}: length {length:.1f} mm", rotation=-roof.hip_elev[j], fontsize=8,
             ha="left", va="bottom", rotation_mode="anchor", color="#2b1a0e", zorder=7)
    ax2.set_xlim(min(uw0, -dowel_d) - 20, max(uw1, e0) + 55)
    ax2.set_ylim(min(-B, z0) - 14, top_axis + 34)
    ax2.set_aspect("equal")
    ax2.set_xlabel(f"mm from the beam axis, along hip {j} (plan direction to wall corner {j})")
    ax2.set_title(f"Hip beam {j} resting on the wall corner", fontsize=10)
    ax2.grid(alpha=0.2)


def plt_polygon(pts, color):
    from matplotlib.patches import Polygon
    return Polygon(pts, closed=True, facecolor=color, edgecolor="#2b1a0e", lw=1.2, zorder=4)


def draw_house(fig, roof, surf, bungalow_h, slat_rows=None, disc_h=None, dowel_d=0.0, section_side=0,
               tile_thickness=0.0, disc=None, view=None, detail="side"):
    """
    Left: 3D picture of the roof on top of the bungalow (walls = measured hexagon, height bungalow_h).
    Right (detail="side"): vertical cross-section through the central beam axis, perpendicular to side
    `section_side`, with the overhang, the bungalow height and the roof height written in.
    Right (detail="hip"): vertical section along hip beam number `section_side`: the beam rests with its
    bottom tip on the top corner of the wall and runs on downwards.
    """
    from matplotlib.patches import Rectangle
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    n = roof.n
    B = float(bungalow_h)
    Pb = roof.P_base
    fig.clf()
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    wood, wood_dark = "#d9b77e", "#8a6a3b"
    for i in range(n):                                       # bungalow walls (log look)
        a, b = Pb[i], Pb[(i + 1) % n]
        wall = [[a[0], a[1], -B], [b[0], b[1], -B], [b[0], b[1], 0.0], [a[0], a[1], 0.0]]
        ax.add_collection3d(Poly3DCollection([wall], facecolor=wood, edgecolor=wood_dark, linewidths=0.6))
        z = -15.0
        while z > -B + 1:
            ax.plot([a[0], b[0]], [a[1], b[1]], [z, z], color=wood_dark, lw=0.5)
            z -= 15.0
    for i in range(n):                                       # roof faces
        shade = 0.55 + 0.35 * (0.5 + 0.5 * math.cos(2 * math.pi * i / n + 0.6))
        tri = [surf.eave[i], surf.eave[(i + 1) % n], surf.top[i]]
        ax.add_collection3d(Poly3DCollection([tri], facecolor=(0.55 * shade + 0.1, 0.3 * shade, 0.18 * shade),
                                             edgecolor="#2b1a0e", linewidths=0.8))
    for r in (slat_rows or []):                              # tile courses
        if r["course"] > 1:
            a, b = surf.edge_at(r["face"], r["s_from"] * surf.sin_pitch[r["face"]])
            ax.plot(*zip(a, b), color="#2b1a0e", lw=0.5)
    mb = np.vstack([Pb, Pb[:1]])                             # top of the walls = where the roof starts
    ax.plot(mb[:, 0], mb[:, 1], np.zeros(len(mb)), color="limegreen", lw=1.8)
    z_axis = _roof_z(surf, roof.axy)
    ax.plot([roof.axy[0]] * 2, [roof.axy[1]] * 2, [-B, z_axis + 8], color="#6b3f1d", lw=5, solid_capstyle="round")
    pts = np.vstack([[p[0], p[1], zz] for p in Pb for zz in (-B, 0.0)] + [list(e) for e in surf.eave] +
                    [list(t) for t in surf.top] + [[roof.axy[0], roof.axy[1], z_axis + 8]])
    ax.set_xlim(pts[:, 0].min(), pts[:, 0].max())
    ax.set_ylim(pts[:, 1].min(), pts[:, 1].max())
    ax.set_zlim(pts[:, 2].min(), pts[:, 2].max())
    ax.set_box_aspect(np.ptp(pts, axis=0))
    ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]"); ax.set_zlabel("z [mm]")
    ax.set_title("Roof on the bungalow (green = top of the walls)", fontsize=10)
    ax.view_init(elev=view[0], azim=view[1]) if view else ax.view_init(elev=16, azim=-62)

    ax2 = fig.add_subplot(1, 2, 2)
    if detail == "hip":
        _hip_detail(ax2, roof, surf, B, disc, disc_h, dowel_d, int(section_side) % n)
        fig.subplots_adjust(left=0.03, right=0.985, bottom=0.12, top=0.92, wspace=0.12)
        return
    # ---- cross-section
    k = int(section_side) % n
    e = Pb[(k + 1) % n] - Pb[k]
    e = e / np.linalg.norm(e)
    nu = np.array([e[1], -e[0]])                             # outward normal of side k
    c = roof.axy
    uw0, uw1 = _ray_range(Pb, c, nu)                         # wall faces: opposite side .. side k
    ue0, ue1 = _ray_range(surf.eave[:, :2], c, nu)           # roof edge
    h_top = (max([r["lift"] for r in slat_rows]) + tile_thickness) if slat_rows else tile_thickness

    def profile(h):
        us = np.linspace(ue0 - 60, ue1 + 60, 1200)
        zs = np.array([_roof_z(surf, c + u * nu, h) for u in us])
        m = zs >= surf.eave_z - 1e-9
        return us[m], zs[m]
    u0, z0 = profile(0.0)
    ax2.add_patch(Rectangle((uw0, -B), uw1 - uw0, B, facecolor=wood, edgecolor=wood_dark, lw=1.2, zorder=1))
    zz = -15.0
    while zz > -B + 1:
        ax2.plot([uw0, uw1], [zz, zz], color=wood_dark, lw=0.5, zorder=1)
        zz -= 15.0
    if h_top > 1e-9:
        u1, z1 = profile(h_top)
        ax2.fill(np.concatenate([u1, u0[::-1]]), np.concatenate([z1, z0[::-1]]), color="#b5651d", alpha=0.9, zorder=3)
        ax2.plot(u1, z1, color="#2b1a0e", lw=1.0, zorder=4)
    ax2.plot(u0, z0, color="#2b1a0e", lw=1.4, zorder=4)
    top_axis = _roof_z(surf, c)
    if dowel_d > 0:
        ax2.add_patch(Rectangle((-dowel_d / 2, -B), dowel_d, B + top_axis + 8, facecolor="#6b3f1d", edgecolor="k",
                                lw=0.8, zorder=2))
    if disc is not None and disc_h is not None:
        d0, d1 = _ray_range(disc["corners"] + c, c, nu)
        ax2.add_patch(Rectangle((d0, disc_h - 2.5), d1 - d0, 5, facecolor="navy", alpha=0.85, zorder=5))
        ax2.text(d1 - 2, disc_h + 9, f"disc, {disc_h:.0f} mm", fontsize=7, va="center", ha="right", color="navy",
                 bbox=dict(fc="white", ec="none", alpha=0.8, pad=1), zorder=6)
    ax2.axhline(0, color="limegreen", lw=0.8, ls="--", zorder=0)
    ax2.axhline(-B, color="grey", lw=0.8, zorder=0)

    def dim(x0, y0, x1, y1, text, dx=0.0, dy=0.0, rot=0):
        ax2.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="<->", color="firebrick", lw=1.0),
                     zorder=6)
        ax2.text((x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy, text, color="firebrick", fontsize=8, ha="center",
                 va="center", rotation=rot, zorder=6, bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
    ov = surf.overhang_side[k]
    ez = surf.eave_z
    ymark = ez - 8.0
    ax2.plot([uw1, uw1], [0, ymark - 4], color="firebrick", lw=0.6, ls=":")
    ax2.plot([ue1, ue1], [ez, ymark - 4], color="firebrick", lw=0.6, ls=":")
    dim(uw1, ymark, ue1, ymark, f"overhang {ov:.1f} mm", dy=-9)
    if surf.overlap > 0.5:
        xv = ue1 + 16
        ax2.plot([ue1, xv + 3], [0, 0], color="firebrick", lw=0.6, ls=":")
        ax2.plot([ue1, xv + 3], [ez, ez], color="firebrick", lw=0.6, ls=":")
        dim(xv, 0, xv, ez, f"{surf.overlap:.1f}", dx=11, rot=90)
        ax2.text(xv + 22, ez / 2, "overlap with the wall", rotation=90, fontsize=7, va="center", color="#555555")
    xl = min(uw0, ue0) - 22
    dim(xl, -B, xl, 0, f"{B:.0f}", dx=-9, rot=90)
    dim(xl, 0, xl, top_axis, f"{top_axis:.0f}", dx=-9, rot=90)
    ax2.text(xl + 5, -B / 2, "bungalow", rotation=90, fontsize=7, va="center", color="#555555")
    ax2.text(xl + 5, top_axis / 2, "roof", rotation=90, fontsize=7, va="center", color="#555555")
    ax2.text(ue1 * 0.55, _roof_z(surf, c + 0.55 * ue1 * nu, h_top) + 8, f"{roof.pitch[k]:.1f}\u00b0", fontsize=8,
             color="#2b1a0e")
    ax2.set_xlim(xl - 14, max(uw1, ue1) + 52)
    ax2.set_ylim(min(-B, ez) - 14, top_axis + 34)
    ax2.set_aspect("equal")
    ax2.set_xlabel(f"mm from the beam axis, towards side {k}  (to the left: the opposite side)")
    ax2.set_title(f"Cross-section through the beam axis, perpendicular to side {k}", fontsize=10)
    ax2.grid(alpha=0.2)
    fig.subplots_adjust(left=0.03, right=0.985, bottom=0.12, top=0.92, wspace=0.12)


# ------------------------------- 3D / plan plot ------------------------------
def plot_roof(roof, surf, slat_rows, disc_height, show=True, save=None):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    n = roof.n
    spine, ridge = disc_hexagons(roof, surf, disc_height)
    fig = plt.figure(figsize=(14, 6.8))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    cmap = plt.get_cmap("tab10")

    for i in range(n):                                       # roof surface faces
        tri = [surf.eave[i], surf.eave[(i + 1) % n], surf.top[i]]
        ax.add_collection3d(Poly3DCollection([tri], facecolor=cmap(i), alpha=0.30, edgecolor="none"))
    for i in range(n):                                       # slat lines
        zs = sorted({r["height_from"] for r in slat_rows if r["face"] == i} |
                    {r["height_to"] for r in slat_rows if r["face"] == i})
        for z in zs:
            a, b = surf.edge_at(i, z)
            ax.plot(*zip(a, b), color="saddlebrown", lw=0.8)
    e = np.vstack([surf.eave, surf.eave[:1]])                # roof-surface eave
    ax.plot(e[:, 0], e[:, 1], e[:, 2], "k-", lw=2)
    mb = np.vstack([roof.P_base, roof.P_base[:1]])           # measured hexagon
    ax.plot(mb[:, 0], mb[:, 1], np.zeros(len(mb)), color="green", lw=1.5)
    for j in range(n):
        ax.plot(*zip(surf.eave[j], surf.top[j]), color="firebrick", lw=2.2)     # roof hips (ridges)
        ax.plot(*zip(roof.P3[j], roof.A), color="grey", lw=1, ls=":")           # spine lines
        ax.text(*(roof.P_base[j].tolist() + [0.03 * roof.H]), f"P{j}", fontsize=10, weight="bold")
    ax.plot([roof.axy[0]] * 2, [roof.axy[1]] * 2, [-0.25 * roof.H, roof.H], "k:", lw=1.5)
    for Q, col in ((spine, "navy"), (ridge, "royalblue")):
        q = np.vstack([Q, Q[:1]])
        ax.plot(q[:, 0], q[:, 1], [disc_height] * len(q), color=col, lw=2, ls="--")
    pts = np.vstack([surf.eave, surf.top, roof.P3, roof.A, [roof.axy[0], roof.axy[1], -0.25 * roof.H]])
    ax.set_xlim(pts[:, 0].min(), pts[:, 0].max())
    ax.set_ylim(pts[:, 1].min(), pts[:, 1].max())
    ax.set_zlim(pts[:, 2].min(), pts[:, 2].max())
    ax.set_box_aspect(np.ptp(pts, axis=0))
    ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]"); ax.set_zlabel("z above roof start [mm]")
    ax.set_title("Red = ridges, green = measured hexagon, grey dotted = beam bottom-tip lines,\n"
                 f"navy / blue dashed = inner / outer disc hexagon at {disc_height:.0f} mm", fontsize=9)

    ax2 = fig.add_subplot(1, 2, 2)
    cen = roof.P_base.mean(axis=0)
    ep = np.vstack([surf.eave[:, :2], surf.eave[:1, :2]])
    ax2.fill(ep[:, 0], ep[:, 1], color="burlywood", alpha=0.35)
    ax2.plot(ep[:, 0], ep[:, 1], "k-", lw=2, label="roof edge at baseplate level")
    bb = np.vstack([roof.P_base, roof.P_base[:1]])
    ax2.plot(bb[:, 0], bb[:, 1], "g-", lw=1.5, label="measured hexagon")
    for Q, col, lab in ((spine, "navy", "disc, inner hexagon"), (ridge, "royalblue", "disc, outer hexagon")):
        q = np.vstack([Q, Q[:1]])
        ax2.plot(q[:, 0], q[:, 1], color=col, lw=1.5, ls="--", label=lab)
    for j in range(n):
        ax2.plot(*zip(roof.axy, surf.eave[j][:2]), color="firebrick", lw=1, ls="--")
        out = roof.P_base[j] - cen
        out = out / np.linalg.norm(out)
        ax2.annotate(f"P{j}\n{roof.fit_angles[j]:.1f}°", roof.P_base[j] + out * 0.45 * np.linalg.norm(surf.eave[j][:2] - roof.P_base[j]) + out * 0.12 * surf.eave_len.mean(),
                     ha="center", va="center", fontsize=9, weight="bold")
        mid = 0.5 * (surf.eave[j][:2] + surf.eave[(j + 1) % n][:2])
        ev = surf.eave[(j + 1) % n][:2] - surf.eave[j][:2]
        nu = np.array([ev[1], -ev[0]]) / np.linalg.norm(ev)
        ax2.annotate(f"side {j}\n{surf.eave_len[j]:.1f}", mid + nu * 0.17 * surf.eave_len.mean(),
                     ha="center", va="center", fontsize=8, color="navy")
    ax2.plot(*roof.axy, "ro", ms=8, label="central beam")
    ax2.set_aspect("equal"); ax2.grid(alpha=0.3)
    ax2.set_xlabel("x [mm]"); ax2.set_ylabel("y [mm]")
    ax2.set_title("Plan view (from above); side labels = length of the roof edge")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=3, fontsize=8)
    ax2.margins(0.18)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    if save:
        save = output_path(save)
        fig.savefig(save, dpi=130)
        print(f"saved {save}")
    if show:
        plt.show()


# ---------------------------------- main -------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Hexagonal pyramid roof calculator")
    ap.add_argument("--no-plot", action="store_true", help="text report only")
    ap.add_argument("--save", metavar="PNG", help="save the figure to this file")
    ap.add_argument("--csv", metavar="PREFIX", help="write PREFIX_slats.csv and PREFIX_hips.csv")
    ap.add_argument("--templates", metavar="PDF", help="write the 1:1 print templates (disc + faces) to this PDF")
    ap.add_argument("--house", metavar="PNG", help="save a picture of the roof on the bungalow + cross-section")
    args = ap.parse_args()

    roof = build_roof(SIDES, ANGLES, apex=APEX, drive=DRIVE, value=VALUE, ref=REF,
                      sig_len=SIGMA_LEN_MM, sig_ang_deg=SIGMA_ANG_DEG)
    surf = Surface(roof, BEAM_SIDE)
    for w in surf.apply_overhang(OVERHANG_MODE, OVERHANG):
        print("!!", w)
    slats = slat_table(surf, SLAT_WIDTH, OVERLAP_ROOFING_TILES, SLAT_TOP_BELOW_APEX,
                       ROOFING_TILE_THICKNESS, TILE_STACKING)
    faces = face_templates(surf, slats, FACE_CUT_HEIGHT, FACE_TEMPLATE_OFFSET)
    disc = disc_template(roof, surf, DISC_HEIGHT, DISC_NOTCH_LEG, 90.0, DOWEL_DIAMETER)
    print_report(roof, surf, SIDES, ANGLES, DRIVE, VALUE, REF, slats, SLAT_WIDTH, OVERLAP_ROOFING_TILES,
                 DISC_HEIGHT, BUNGALOW_HEIGHT, OVERHANG, ROOFING_TILE_THICKNESS, TILE_STACKING, faces, disc,
                 OVERHANG_MODE)
    if args.csv:
        write_csv(args.csv, slats, hip_table(roof, surf, DISC_HEIGHT))
    if args.templates:
        template_path = output_path(args.templates)
        for note in export_templates_pdf(template_path, faces, disc):
            print("!!", note)
        print(f"wrote {template_path}")
    if args.house:
        house_path = output_path(args.house)
        from matplotlib.figure import Figure
        fig = Figure(figsize=(14, 6.6))
        draw_house(fig, roof, surf, BUNGALOW_HEIGHT, slats, DISC_HEIGHT, DOWEL_DIAMETER, 0, ROOFING_TILE_THICKNESS, disc)
        fig.savefig(house_path, dpi=130)
        print(f"saved {house_path}")
    if not args.no_plot or args.save:
        plot_roof(roof, surf, slats, DISC_HEIGHT, show=not args.no_plot, save=args.save)


if __name__ == "__main__":
    main()
