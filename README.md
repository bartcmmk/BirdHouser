# Birdhouse roof calculator

A calculator for building a **hexagonal pyramid roof** for a birdhouse (a "bungalow" with six walls).
The roof is made of six hip beams resting on a notched disc around a central dowel, covered with
horizontal roofing tiles (slats).

You measure the six sides and six corner angles of the top of the walls. The program then works out
everything you need to cut and assemble the roof, even when the hexagon is not perfectly regular:

- a **best-fit hexagon** from your (slightly inconsistent) measurements, plus an optional fix for an
  angle sum that is not 720°
- the roof **pitch**, **dihedral angles** between the faces and the apex height
- a **cut list for the hip beams**: length, elevation, level/plumb cut angles, and the cross-section
  cut of a square beam standing on its corner
- the **overhang**: how far the roof sticks out past the walls, or how far it hangs down along them
- the **notched disc** on the central dowel: incut positions, sizes and the dowel hole
- a **cut list for every roofing tile**: lengths of the visible and hidden edges, mitre and bevel
  angles, with tile overlap, thickness and stacking taken into account
- **1:1 print templates (PDF)** of the disc and the six roof faces, for cardboard test pieces or
  marking out wood
- 3D views, a plan view, and a picture of the roof on the bungalow with a cross-section

## Files

| File | What it is |
|---|---|
| `birdhouse_roof.py` | The calculation engine. Also runs on its own from the command line. |
| `birdhouse_roof_ui.py` | A desktop window (ttkbootstrap) on top of the engine, with live results. |
| `Dummy_data/birdhouse_inputs.json` | Example inputs, tracked by git. The window starts from these the first time it runs. |
| `inputs/` | Your own measurements, ignored by git. The window saves its last-used inputs here (`birdhouse_inputs.json`) when you close it, and **Save inputs… / Load inputs…** open here. |
| `output/` | Generated files (PDF, CSV, PNG, text report). Created when needed and ignored by git. |

## Installation

You need Python 3.8 or newer.

```powershell
pip install numpy scipy matplotlib ttkbootstrap
```

`ttkbootstrap` is only needed for the window. The command-line script needs only numpy, scipy and
matplotlib.

## Using the window (recommended)

```powershell
python birdhouse_roof_ui.py
```

- Enter your measurements and choices on the left. The results on the right update as you type.
  Untick **Auto-update** and press **Calculate** if you'd rather update them yourself.
- If the angles don't add up to 720°, **Fix angle sum** corrects them. There are several ways to
  share out the difference; the default keeps your side lengths and makes the hexagon close exactly.
  **Undo** puts your original angles back.
- **Save inputs… / Load inputs…** store and restore a full set of inputs as JSON, in `inputs/`.
- **Export CSV…** writes the tile and hip-beam cut lists.
- **Print templates (PDF)…** writes the true-size templates.

Result tabs: *3D and plan view*, *House view*, *Summary*, *Hexagon*, *Hip beams*, *Roof faces*,
*Face templates*, *Notched disc*, *Roofing tiles* and *Text report*. The text report can be copied
or saved as a `.txt` file.

## Using the command line

Edit the `INPUT` block at the top of `birdhouse_roof.py`, then run:

```powershell
python birdhouse_roof.py                       # text report + interactive plot
python birdhouse_roof.py --no-plot             # text report only
python birdhouse_roof.py --save roof.png       # also save the 3D/plan figure
python birdhouse_roof.py --csv cutlist         # cutlist_slats.csv and cutlist_hips.csv
python birdhouse_roof.py --templates print.pdf # 1:1 templates of the disc and the faces
python birdhouse_roof.py --house house.png     # the roof on the bungalow + cross-section
```

All generated files go into `output/`.

## Inputs

All lengths are in mm and all angles in degrees.

| Input | Meaning |
|---|---|
| Sides / angles | The six side lengths and six **interior** angles of the hexagon on top of the walls |
| Bungalow height | From the bottom of the bungalow to the top of the walls (the "roof start") |
| Beam side | Side of the square hip-beam cross-section (0 = ignore beam thickness) |
| Overhang mode / overhang | `horizontal`: mm between the wall and the roof edge, seen from above. `vertical`: mm the roof hangs down along the walls |
| Apex | Where the central dowel is: the centroid of the hexagon, an (x, y) position, or distances to two corners |
| Drive / value / reference | What you choose: apex `height`, `dihedral` or `pitch`. The other two are calculated. On an irregular roof every face differs, so pick one face/hip as the reference, or the mean |
| Disc height, dowel diameter, notch leg | The notched disc: height above the roof start, size of the dowel hole, and the length of each side of the 90° incuts |
| Tile width, overlap, thickness, stacking | Tile width along the slope, how much each tile covers the one below, and how tiles lie: `shingle`, `cumulative` or `flat` |
| Tiles stop below apex | Leave this much room (vertically) below the top |
| Face cut height, template offset | Cut the face templates off at a height (trapezoids instead of triangles), and lift the template surface above the beams |
| Sigma length / angle | How accurate you think your measurements are. Used by the best-fit and its warnings |

## Conventions

Seen **from above**:

- Corners are numbered 0–5 **counter-clockwise**. Side *i* runs from corner *i* to corner *i+1*.
- Angle *i* is the interior angle at corner *i*.
- Hip beam *j* sits on corner *j*. Face *i* lies above side *i*.
- Corner 0 is the origin (0, 0) and corner 1 lies on the +x axis.
- **Pitch** is the angle between a roof face and the horizontal. **Dihedral** is the interior angle
  between two neighbouring faces (180° would be flat).

## How the model works (short version)

- Six sides plus six angles is more than you need to define a hexagon, so measurement errors make
  them disagree. A weighted least-squares fit finds the hexagon that matches them best, and the
  report shows the difference for every measurement.
- Each hip beam is a square bar standing on one corner, with its **bottom tip on a wall corner**.
  Its top is bevelled to the roof's dihedral angle. The tiles lie on those bevels, so the roof
  surface sits slightly above and outside the "spine" pyramid formed by the beam tips.
- The beams continue down past the wall corners to form the overhang. The top of the roof stays
  where it is.
- The tiles are horizontal, so every tile is a trapezoid. Their lengths are calculated on the
  raised surface where each tile actually lies, taking stacking and thickness into account.

## Printing the templates

Print the PDF at **100 % / actual size**, not "fit to page". Each page has a 100 mm scale bar: check
it with a ruler before you cut. Pages are A4 or A3 depending on the size of the piece. If a piece
doesn't fit on A3, the program tells you.
