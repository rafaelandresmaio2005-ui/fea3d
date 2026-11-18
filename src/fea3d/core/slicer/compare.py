"""Check the regions of a part against the G-code the slicer made for it.

Each extruding line of the G-code has a line type (feature). Walls should fall in the
WALL region, top/bottom and solid infill in SOLID, sparse infill in INFILL. Points are
sampled along the lines, and the share of the extruded length that falls in the expected
region is reported, per region and per line type.

``fea3d-regions project.3mf [--object NAME] [--gcode plate.gcode.3mf]`` prints the
regions of each object and, with ``--gcode``, how well they match the slicer.
"""

import argparse
import sys
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fea3d.core.geometry.regions import Region, RegionError, RegionSettings, Segmentation, segment
from fea3d.core.slicer.gcode_paths import ExtrusionPaths, read_paths

#: Region each line type belongs to: Bambu Studio, Orca Slicer and PrusaSlicer names.
#: Line types not listed (brim, support, ironing, gap fill, "Floating vertical shell" from
#: "ensure vertical shell thickness", ...) are reported but not scored.
FEATURE_REGION: dict[str, Region] = {
    "Outer wall": Region.WALL,
    "Inner wall": Region.WALL,
    "Overhang wall": Region.WALL,
    "External perimeter": Region.WALL,
    "Perimeter": Region.WALL,
    "Overhang perimeter": Region.WALL,
    "Sparse infill": Region.INFILL,
    "Internal infill": Region.INFILL,
    "Internal solid infill": Region.SOLID,
    "Solid infill": Region.SOLID,
    "Top surface": Region.SOLID,
    "Top solid infill": Region.SOLID,
    "Bottom surface": Region.SOLID,
    "Bridge": Region.SOLID,
    "Bridge infill": Region.SOLID,
    "Internal Bridge": Region.SOLID,
}

SAMPLE_SPACING = 1.0  # mm


@dataclass(frozen=True)
class FeatureRow:
    feature: str
    length: float  # mm of extruded line on the part
    expected: Region | None
    #: Share of the length in each region (OUTSIDE, WALL, SOLID, INFILL).
    shares: tuple[float, float, float, float]

    @property
    def matched(self) -> float | None:
        return None if self.expected is None else self.shares[self.expected]


@dataclass(frozen=True)
class Agreement:
    rows: tuple[FeatureRow, ...]
    #: Share of the scored length in the expected region, per region and overall.
    by_region: dict[Region, float]
    overall: float


def compare(segmentation: Segmentation, paths: ExtrusionPaths, bounds: np.ndarray) -> Agreement:
    """Agreement of ``segmentation`` with the extrusion ``paths`` inside ``bounds`` (2, 3).

    ``bounds`` (the part's bounding box) keeps the lines of other objects on the plate
    and the brim out; it is widened by 0.5 mm in XY.
    """
    points, features, weights = paths.sample(SAMPLE_SPACING)
    low, high = bounds[0] - [0.5, 0.5, 1e-6], bounds[1] + [0.5, 0.5, 1e-6]
    near = np.all((points >= low) & (points <= high), axis=1)
    points, features, weights = points[near], features[near], weights[near]
    regions = segmentation.classify(points)
    rows = []
    scored_total = 0.0
    scored_hit = 0.0
    region_total = dict.fromkeys((Region.WALL, Region.SOLID, Region.INFILL), 0.0)
    region_hit = dict(region_total)
    for index, name in enumerate(paths.feature_names):
        mine = features == index
        length = float(weights[mine].sum())
        if length == 0:
            continue
        shares = np.bincount(regions[mine], weights=weights[mine], minlength=4) / length
        expected = FEATURE_REGION.get(name)
        rows.append(FeatureRow(name, length, expected, tuple(float(s) for s in shares)))
        if expected is not None:
            scored_total += length
            scored_hit += length * shares[expected]
            region_total[expected] += length
            region_hit[expected] += length * shares[expected]
    rows.sort(key=lambda r: -r.length)
    by_region = {r: region_hit[r] / region_total[r] for r in region_total if region_total[r] > 0}
    overall = scored_hit / scored_total if scored_total else 0.0
    return Agreement(tuple(rows), by_region, overall)


def read_gcode_paths(path: str | Path, plate: int | None = None) -> ExtrusionPaths:
    """Extrusion paths of a .gcode file or of one plate of a sliced .gcode.3mf."""
    path = Path(path)
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            names = sorted(n for n in archive.namelist() if n.endswith(".gcode"))
            if plate is not None:
                names = [n for n in names if n.endswith(f"plate_{plate}.gcode")]
            if not names:
                raise ValueError(
                    f"{path.name} has no G-code" + (f" for plate {plate}" if plate else "")
                )
            text = archive.read(names[0]).decode("utf-8", errors="replace")
    else:
        text = path.read_text(encoding="utf-8", errors="replace")
    return read_paths(text.splitlines())


def format_regions(name: str, segmentation: Segmentation) -> str:
    volumes = segmentation.volumes()
    total = sum(volumes.values())
    s = segmentation.settings
    lines = [
        name,
        f"  {len(segmentation.layers)} layers of {s.layer_height:g} mm "
        f"(first {s.first_layer_height:g} mm); {s.wall_loops} walls; "
        f"{s.top_layers} top and {s.bottom_layers} bottom layers",
    ]
    for region in (Region.WALL, Region.SOLID, Region.INFILL):
        share = volumes[region] / total * 100 if total else 0.0
        lines.append(f"  {region.name.lower():6s} {volumes[region]:10.1f} mm³  {share:5.1f} %")
    lines.extend(f"  warning: {w}" for w in segmentation.warnings)
    return "\n".join(lines)


def format_agreement(agreement: Agreement) -> str:
    lines = ["  match with the slicer's G-code (share of extruded length):"]
    for region, share in agreement.by_region.items():
        lines.append(f"    {region.name.lower():6s} {share * 100:5.1f} %")
    lines.append(f"    all    {agreement.overall * 100:5.1f} %")
    lines.append("  line type                    length   expected  wall  solid infill outside")
    for row in agreement.rows:
        expected = row.expected.name.lower() if row.expected is not None else "-"
        o, w, s, i = (x * 100 for x in row.shares)
        lines.append(
            f"    {row.feature[:26]:26s} {row.length:8.0f} mm {expected:7s} "
            f"{w:5.1f} {s:5.1f} {i:5.1f} {o:5.1f}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    from fea3d.core.slicer.model3mf import read_3mf

    parser = argparse.ArgumentParser(
        prog="fea3d-regions",
        description="Split each object of a project 3MF into walls, top/bottom and infill.",
    )
    parser.add_argument("project", type=Path, help="project 3MF (with the geometry)")
    parser.add_argument("--object", help="only this object (name or id)")
    parser.add_argument("--gcode", type=Path, help="sliced .gcode.3mf or .gcode to compare with")
    args = parser.parse_args(argv)
    try:
        model = read_3mf(args.project)
        if args.object is None:
            objects = model.objects
        else:
            key = int(args.object) if args.object.isdigit() else args.object
            objects = [model.object(key)]
        if args.gcode is not None and not args.gcode.is_file():
            raise ValueError(f"{args.gcode} does not exist")
    except (ValueError, KeyError, OSError) as error:
        message = error.args[0] if isinstance(error, KeyError) else error
        print(f"fea3d-regions: {message}", file=sys.stderr)
        return 1
    status = 0
    cache: dict[int | None, ExtrusionPaths] = {}
    for obj in objects:
        name = f"{obj.name} (object {obj.id})"
        try:
            settings = RegionSettings.from_slicer(model.settings_for(obj))
            mesh = obj.mesh()
            segmentation = segment(mesh, settings)
        except RegionError as error:
            print(f"{name}\n  error: {error}")
            status = 1
            continue
        if obj.modifiers:
            segmentation.warnings.append(
                f"{len(obj.modifiers)} modifier parts are not applied to the regions yet"
            )
        print(format_regions(name, segmentation))
        if args.gcode is None:
            continue
        plate = obj.plates[0] if obj.plates else None
        try:
            if plate not in cache:
                cache[plate] = read_gcode_paths(args.gcode, plate)
        except ValueError as error:
            print(f"  not compared: {error}")
            continue
        agreement = compare(segmentation, cache[plate], mesh.bounds)
        if not agreement.by_region:
            print("  not compared: the G-code has no lines on this object")
        else:
            print(format_agreement(agreement))
    for warning in model.warnings:
        print(f"warning: {warning}")
    return status


if __name__ == "__main__":
    sys.exit(main())
