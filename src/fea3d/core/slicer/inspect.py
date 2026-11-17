"""Command line: list what is inside a slicer file and count its G-code markers.

    fea3d-inspect part.gcode.3mf            # summary
    fea3d-inspect part.3mf --all-settings   # every setting, not just the main ones
    fea3d-inspect part.gcode --json         # machine-readable

(or ``python -m fea3d.core.slicer.inspect ...``)
"""

import argparse
import json
import sys
from typing import Any

from fea3d.core.slicer.archive import SlicerFile, SlicerFileError, read_slicer_file
from fea3d.core.slicer.gcode_markers import MARKER_NAMES, Dialect, Marker, MarkerReport

#: Settings that matter for the structural model, shown by default.
MAIN_SETTINGS = (
    "printer_model",
    "printer_settings_id",
    "print_settings_id",
    "filament_settings_id",
    "nozzle_diameter",
    "layer_height",
    "initial_layer_print_height",
    "line_width",
    "outer_wall_line_width",
    "inner_wall_line_width",
    "sparse_infill_line_width",
    "internal_solid_infill_line_width",
    "top_surface_line_width",
    "wall_loops",
    "top_shell_layers",
    "bottom_shell_layers",
    "sparse_infill_density",
    "sparse_infill_pattern",
    "filament_type",
    "nozzle_temperature",
    "hot_plate_temp",
    "textured_plate_temp",
    "fan_max_speed",
    "outer_wall_speed",
)
_DIALECT_NAMES = {
    Dialect.BAMBU: "Bambu Studio",
    Dialect.ORCA: "Orca Slicer / PrusaSlicer",
    Dialect.MIXED: "mixed (both dialects!)",
    Dialect.UNKNOWN: "unknown (no markers found)",
}
_MAX_LIST = 8


def _value(value: Any) -> str:
    if isinstance(value, list):
        shown = ", ".join(map(str, value[:_MAX_LIST]))
        return f"[{shown}, ... ({len(value)} values)]" if len(value) > _MAX_LIST else f"[{shown}]"
    return str(value)


def _size(n: float) -> str:
    for unit in ("B", "kB", "MB"):
        if n < 1000:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000
    return f"{n:.1f} GB"


def _range(report: MarkerReport, marker: Marker) -> str:
    r = report.ranges[marker]
    return "" if r.low is None else f"  ({r.low:g} to {r.high:g} mm)"


def format_report(info: SlicerFile, all_settings: bool = False) -> str:
    out: list[str] = [f"{info.path.name}: {info.kind}"]
    meta = info.model_metadata
    if "Application" in meta:
        out.append(f"Application: {meta['Application']}")
    if any(k in meta for k in ("Title", "Designer", "License")):
        out.append(
            "Model: "
            + " | ".join(
                f"{k.lower()} {meta[k]}" for k in ("Title", "Designer", "License") if meta.get(k)
            )
        )
    if info.printer_model:
        out.append(f"Printer: {info.printer_model}")

    if info.entries:
        total = sum(e.size for e in info.entries)
        out.append(f"\nContents ({len(info.entries)} files, {_size(total)}):")
        out += [f"  {_size(e.size):>9}  {e.name}" for e in info.entries]

    if info.plates:
        plates = ", ".join(
            f"{p.index} ({p.gcode_file})" if p.gcode_file else f"{p.index} (not sliced)"
            for p in info.plates
        )
        out.append(f"\nPlates: {plates}")
    if info.mesh_files:
        out.append(f"Mesh files: {', '.join(info.mesh_files)}")
    if info.objects:
        out.append(f"Objects ({len(info.objects)}):")
        types = info.settings.get("filament_type")
        for obj in info.objects:
            details = [f"{obj.parts} part(s)"] if obj.parts else []
            if obj.filament is not None:
                kind = ""
                if isinstance(types, list) and 0 < obj.filament <= len(types):
                    kind = f" ({types[obj.filament - 1]})"
                details.append(f"filament {obj.filament}{kind}")
            if obj.plates:
                details.append("plate " + ", ".join(map(str, obj.plates)))
            out.append(f"  {obj.name}" + (f": {', '.join(details)}" if details else ""))
            out += [f"      {k}" + (f" = {v}" if v else "") for k, v in obj.overrides.items()]
    for filament in info.filaments_used:
        out.append(
            f"Filament used: #{filament.get('id', '?')} {filament.get('type', '?')}, "
            f"{filament.get('used_g', '?')} g, {filament.get('used_m', '?')} m"
        )

    if info.settings:
        shown = (
            sorted(info.settings)
            if all_settings
            else [k for k in MAIN_SETTINGS if k in info.settings]
        )
        hint = "" if all_settings else "; --all-settings lists them all"
        out.append(f"\nSettings ({len(info.settings)} in {info.settings_source}{hint}):")
        out += [f"  {k} = {_value(info.settings[k])}" for k in shown]
    else:
        out.append("\nSettings: none found")

    for name, report in info.gcode.items():
        out += ["", *_format_gcode(name, report)]
    return "\n".join(out)


def _format_gcode(name: str, report: MarkerReport) -> list[str]:
    dialect = report.dialect
    out = [f"G-code {name}: {report.lines:,} lines, markers in {_DIALECT_NAMES[dialect]} form"]
    if report.generator:
        out.append(f"  generated by {report.generator}")
    for d in (Dialect.BAMBU, Dialect.ORCA):
        out.append(f"  {_DIALECT_NAMES[d]} markers:")
        for marker, marker_name in MARKER_NAMES[d].items():
            count = report.counts[marker_name]
            extra = _range(report, marker) if count and marker in report.ranges else ""
            out.append(f"    {marker.value:<13} ;{marker_name:<13} {count:>8,}{extra}")
    declared = f" (header says {report.declared_layers})" if report.declared_layers else ""
    out.append(f"  Layers: {report.layers:,}{declared}")
    if report.features:
        features = ", ".join(f"{k} {v:,}" for k, v in report.features.most_common())
        out.append(f"  Line types: {features}")
    if missing := report.missing():
        out.append(f"  Missing: {', '.join(m.value for m in missing)}")
    if report.bad_values:
        out.append(f"  Unreadable marker values: {report.bad_values}")
    return out


def to_json(info: SlicerFile) -> dict[str, Any]:
    return {
        "file": info.path.name,
        "kind": info.kind,
        "model_metadata": info.model_metadata,
        "printer_model": info.printer_model,
        "entries": [vars(e) for e in info.entries],
        "plates": [vars(p) for p in info.plates],
        "objects": [vars(o) for o in info.objects],
        "mesh_files": info.mesh_files,
        "filaments_used": info.filaments_used,
        "settings_source": info.settings_source,
        "settings": info.settings,
        "gcode": {
            name: {
                "lines": r.lines,
                "dialect": r.dialect.value,
                "generator": r.generator,
                "layers": r.layers,
                "declared_layers": r.declared_layers,
                "markers": dict(r.counts),
                "line_types": dict(r.features),
                "ranges_mm": {m.value: [v.low, v.high] for m, v in r.ranges.items()},
                "missing": [m.value for m in r.missing()],
            }
            for name, r in info.gcode.items()
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fea3d-inspect",
        description="List the contents and settings of a 3MF, .gcode.3mf or G-code file "
        "and count its G-code markers.",
    )
    parser.add_argument("file", help="3MF project, sliced .gcode.3mf or G-code file")
    parser.add_argument("--all-settings", action="store_true", help="list every setting")
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    args = parser.parse_args(argv)

    try:
        info = read_slicer_file(args.file)
    except SlicerFileError as error:
        print(f"fea3d-inspect: {error}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(to_json(info), indent=2, ensure_ascii=False))
    else:
        print(format_report(info, all_settings=args.all_settings))
    return 0


if __name__ == "__main__":
    sys.exit(main())
