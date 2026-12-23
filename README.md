# IFC Log Cabin

Is there a demand for modelling traditional log cabins as IFC files?
s
Probably not. Still, as a hobby project, I started to explore how to properly model IFC log cabins of natural-looking logs with randomised variations. The models include engineering principles such as mechanical fit, the minimisation of mechanical fasteners by notching the logs, and cascarding principles for air and water tightness.

![Log cabin generated with the IFC Log Cabin addon](images/log-cabin.png)

Here a short AI description of what the Blender addon can do:

**IFC Log Cabin** is a single-file Blender addon (Blender 4.2+) that generates a complete scribe-fit, saddle-notched log cabin from a handful of parameters and converts it to IFC elements in an open [Bonsai](https://bonsaibim.org) project. It lives in the 3D Viewport sidebar under *Log Cabin*.

### Features

- **Log walls** – tapered round logs with scribed lateral grooves and saddle notches at every corner, stacked in alternating courses so perpendicular walls interlock. Optional sawn sill logs bearing on the foundation and a flattened top course.
- **Foundation** – round piles placed under the sills with a configurable maximum span, or the cabin set directly on the ground.
- **Internal walls** – any number of log partitions along X or Y, notched into the outer walls.
- **Floor and ceiling** – chosen independently: round joists notched into the walls, or sawn joists on brackets, decked with staggered sheets.
- **Roof** – gables, ridge and purlins, rafters, sheathing, counter battens, laths, fascia, ridge cap and ridge vents, covered with wooden shingles, stone slates or corrugated iron.
- **Doors and windows** – openings cut through the log courses with lining frames, a movement gap over the head hidden behind head boards, and splines keyed into slots in the log ends so the wall can move past the frame. Openings are checked for overlaps and minimum pier width.
- **Natural variation** – seeded random bow (horizontal and vertical), radial irregularity and knots, so each log looks different while the same seed always gives the same cabin.
- **Materials** – procedural wood shaders in several timber finishes, with grain aligned to each piece.
- **IFC export** – one click turns the generated objects into `IfcWall` (logs grouped per wall), `IfcMember`, `IfcBeam`, `IfcPlate`, `IfcCovering`, `IfcFooting`, `IfcDoor`, `IfcWindow` and `IfcDiscreteAccessory` entities, with materials and surface styles attached.

### Principles

- **Predefined cuts, no booleans.** Every groove and notch is computed from the log schedule – diameters, length and course – rather than by intersecting a log with its neighbours. This keeps the geometry clean, fast to generate and free of boolean artefacts.
- **Alternating butt and top ends.** Each log is laid the opposite way to the one below, so a thick end always beds onto a thin one. The sum of the two radii is then constant along the length, which keeps the wall rising level and makes the scribe depth the same everywhere.
- **Mechanical fit over fasteners.** Logs are held by their own notches and grooves, as in traditional log building, and openings are detailed to allow for the seasonal swelling and shrinking of the wall.
- **Fixed-topology cross-sections.** Each log section is a circle whose underside is replaced by the groove arc and the flat of any saddle notch. The outline always has the same number of points, so the mesh never needs resampling.

### Detailed view

A cutaway of the same cabin, showing the notched corners, the ceiling joists and decking, the ridge and purlins, the roof build-up from sheathing to laths and covering, and the framed door and window openings.

![Cutaway of a log cabin showing the structure and roof build-up](images/log-cabin-cutaway.png)

