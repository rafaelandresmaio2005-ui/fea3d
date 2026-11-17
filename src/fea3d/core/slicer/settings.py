"""Resolve the slicer settings into the values one object (or modifier) is printed with.

``Metadata/project_settings.config`` holds every setting of the print, filament and printer
presets, but not always as the single value the G-code uses:

- **Nozzle variants.** Bambu Studio keeps some settings once per nozzle variant
  (``print_extruder_variant``: "Direct Drive Standard", "Direct Drive High Flow", ...).
  The P2S stores ``outer_wall_speed = [200, 500, 500]``; with a standard nozzle the print
  uses 200. Filament settings are kept per filament *and* variant (``filament_self_index``
  and ``filament_extruder_variant``: 6 filaments x 3 variants = 18 values), and the
  machine limits as a (normal, silent) pair per variant.
- **Filaments.** Filament settings have one value per filament slot; an object uses the
  value of its own slot.
- **Overrides.** An object, and each modifier inside it, may change any setting.

:meth:`SlicerSettings.resolved` does the first step and gives the same values that Bambu
Studio writes in the G-code config block (checked against a real P2S file).
:meth:`SlicerSettings.effective` does all three. Keys this module does not know are kept as
they are, so nothing is lost.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

from pydantic import ValidationError

from fea3d.core.schemas.printing import PrintSettings
from fea3d.core.units import FRACTION, to_internal


def _names(text: str) -> frozenset[str]:
    return frozenset(text.split())


# Settings stored once per nozzle variant, indexed like print_extruder_variant.
# From the Bambu Studio 02.08 P2S profile; they all match the G-code once resolved.
VARIANT_KEYS = _names(
    """
    print_extruder_id print_extruder_variant printer_extruder_id printer_extruder_variant
    bridge_speed default_acceleration deretraction_speed enable_height_slowdown
    enable_overhang_speed gap_infill_speed hotend_cooling_rate hotend_heating_rate
    initial_layer_acceleration initial_layer_infill_speed initial_layer_speed
    initial_layer_travel_acceleration inner_wall_acceleration inner_wall_speed
    internal_solid_infill_speed long_retractions_when_cut nozzle_flush_dataset nozzle_volume
    outer_wall_acceleration outer_wall_speed overhang_1_4_speed overhang_2_4_speed
    overhang_3_4_speed overhang_4_4_speed overhang_totally_speed retract_before_wipe
    retract_length_toolchange retract_lift_above retract_lift_below retract_restart_extra
    retract_restart_extra_toolchange retract_when_changing_layer
    retraction_distances_when_cut retraction_length retraction_minimum_travel
    retraction_speed slowdown_end_acc slowdown_end_height slowdown_end_speed
    slowdown_start_acc slowdown_start_height slowdown_start_speed small_perimeter_speed
    small_perimeter_threshold sparse_infill_acceleration sparse_infill_speed
    support_interface_speed support_speed top_solid_infill_flow_ratio
    top_surface_acceleration top_surface_speed travel_acceleration
    travel_short_distance_acceleration travel_speed travel_speed_z vertical_shell_speed wipe
    wipe_distance z_hop z_hop_types
    """
)

#: Machine limits: a (normal, silent) pair per nozzle variant.
MACHINE_LIMIT_PREFIX = "machine_max_"

# Filament-preset settings whose names do not start with "filament_".
_FILAMENT_KEYS = _names(
    """
    activate_air_filtration additional_cooling_fan_speed additional_fan_full_speed_layer
    chamber_temperatures circle_compensation_speed close_additional_fan_first_x_layers
    close_fan_the_first_x_layers complete_print_exhaust_fan_speed cool_plate_temp
    cool_plate_temp_initial_layer cooling_perimeter_transition_distance
    cooling_slowdown_logic counter_coef_1 counter_coef_2 counter_coef_3 counter_limit_max
    counter_limit_min default_filament_colour diameter_limit during_print_exhaust_fan_speed
    enable_overhang_bridge_fan enable_pressure_advance eng_plate_temp
    eng_plate_temp_initial_layer fan_cooling_layer_time fan_max_speed fan_min_speed
    first_x_layer_fan_speed first_x_layer_part_fan_speed full_fan_speed_layer hole_coef_1
    hole_coef_2 hole_coef_3 hole_limit_max hole_limit_min hot_plate_temp
    hot_plate_temp_initial_layer impact_strength_z ironing_fan_speed
    long_retractions_when_ec no_slow_down_for_cooling_on_outwalls nozzle_temperature
    nozzle_temperature_initial_layer nozzle_temperature_range_high
    nozzle_temperature_range_low overhang_fan_speed overhang_fan_threshold
    overhang_threshold_participating_cooling override_process_overhang_speed
    pre_start_fan_time pressure_advance reduce_fan_stop_start_freq required_nozzle_HRC
    retraction_distances_when_ec slow_down_for_layer_cooling slow_down_layer_time
    slow_down_min_speed supertack_plate_temp supertack_plate_temp_initial_layer
    temperature_vitrification textured_plate_temp textured_plate_temp_initial_layer
    textured_cool_plate_temp textured_cool_plate_temp_initial_layer
    volumetric_speed_coefficients
    """
)

#: Bed temperature setting for each plate type (curr_bed_type), Bambu Studio and Orca.
BED_TEMPERATURE_KEYS = {
    "Cool Plate": "cool_plate_temp",
    "Cool Plate (SuperTack)": "supertack_plate_temp",
    "Supertack Plate": "supertack_plate_temp",
    "Engineering Plate": "eng_plate_temp",
    "High Temp Plate": "hot_plate_temp",
    "Smooth PEI Plate": "hot_plate_temp",
    "Textured PEI Plate": "textured_plate_temp",
    "Textured Cool Plate": "textured_cool_plate_temp",
}


class SettingsError(ValueError):
    """A setting the analysis needs is missing or cannot be read."""


def is_filament_key(key: str) -> bool:
    return key.startswith("filament_") or key in _FILAMENT_KEYS


def _list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(v) for v in value]
    return [] if value in (None, "") else [str(value)]


@dataclass(frozen=True)
class SlicerSettings:
    """The settings of a 3MF exactly as written (``raw``), plus ways to resolve them."""

    raw: Mapping[str, Any] = field(default_factory=dict)

    @property
    def filament_count(self) -> int:
        for key in ("filament_settings_id", "filament_type", "filament_colour"):
            if values := _list(self.raw.get(key)):
                return len(values)
        return 0

    @cached_property
    def variant(self) -> str | None:
        """The nozzle variant in use, e.g. "Direct Drive Standard".

        None when the file has no variants (Orca Slicer, older Bambu Studio) or the printer
        has more than one extruder (not handled yet: the values are then left unresolved).
        """
        extruder_types = _list(self.raw.get("extruder_type"))
        volume_types = _list(self.raw.get("nozzle_volume_type"))
        if len(extruder_types) != 1 or len(volume_types) != 1:
            return None
        variant = f"{extruder_types[0]} {volume_types[0]}"
        return variant if variant in _list(self.raw.get("print_extruder_variant")) else None

    @property
    def warnings(self) -> list[str]:
        if _list(self.raw.get("print_extruder_variant")) and self.variant is None:
            return [
                "settings kept per nozzle variant were not resolved: "
                f"extruder_type={self.raw.get('extruder_type')}, "
                f"nozzle_volume_type={self.raw.get('nozzle_volume_type')}"
            ]
        return []

    @cached_property
    def _resolved(self) -> dict[str, Any]:
        return {key: self._resolve(key, value) for key, value in self.raw.items()}

    def resolved(self) -> dict[str, Any]:
        """Every setting with the nozzle variant applied: what the G-code config block shows."""
        return dict(self._resolved)

    def _resolve(self, key: str, value: Any) -> Any:
        if self.variant is None or not isinstance(value, list):
            return value
        print_variants = _list(self.raw["print_extruder_variant"])
        index = print_variants.index(self.variant)
        if key in VARIANT_KEYS and len(value) == len(print_variants):
            return value[index]
        if key.startswith(MACHINE_LIMIT_PREFIX) and len(value) == 2 * len(print_variants):
            return value[2 * index : 2 * index + 2]
        filament_variants = _list(self.raw.get("filament_extruder_variant"))
        if (
            is_filament_key(key)
            and len(filament_variants) > self.filament_count
            and len(value) == len(filament_variants)
        ):
            return [v for v, fv in zip(value, filament_variants, strict=True) if fv == self.variant]
        return value

    def for_filament(self, filament: int) -> dict[str, Any]:
        """Resolved settings, with filament settings reduced to slot ``filament`` (1-based)."""
        count = self.filament_count
        if not 1 <= filament <= max(count, 1):
            raise SettingsError(f"filament {filament} does not exist (the file has {count})")
        values = {}
        for key, value in self._resolved.items():
            if is_filament_key(key) and isinstance(value, list) and len(value) == count:
                value = value[filament - 1]
            values[key] = value
        return values

    def effective(self, filament: int, *overrides: Mapping[str, str]) -> dict[str, Any]:
        """Settings for an object on slot ``filament``, with its overrides applied in order."""
        values = self.for_filament(filament)
        for layer in overrides:
            values.update(layer)
        return values


def _scalar(values: Mapping[str, Any], key: str) -> str:
    if key not in values:
        raise SettingsError(f"the file has no '{key}' setting")
    value = values[key]
    if isinstance(value, list):
        if len(value) != 1:
            raise SettingsError(f"'{key}' still has {len(value)} values: {value}")
        value = value[0]
    return str(value).strip()


def _number(values: Mapping[str, Any], key: str) -> float:
    text = _scalar(values, key)
    try:
        return float(text)
    except ValueError:
        raise SettingsError(f"'{key}' = {text!r} is not a number") from None


def _width(values: Mapping[str, Any], key: str) -> float:
    """A line width in mm; Orca also allows a percentage of the nozzle diameter."""
    text = _scalar(values, key)
    if text.endswith("%"):
        return float(text[:-1]) / 100 * _number(values, "nozzle_diameter")
    return _number(values, key)


def print_settings(values: Mapping[str, Any]) -> PrintSettings:
    """Convert effective slicer settings (see :meth:`SlicerSettings.effective`) to the schema.

    print_speed is the outer wall speed; line_width is the default line width.
    """
    bed_type = _scalar(values, "curr_bed_type")
    if bed_type not in BED_TEMPERATURE_KEYS:
        raise SettingsError(f"unknown plate type curr_bed_type = {bed_type!r}")
    density = _scalar(values, "sparse_infill_density")
    try:
        infill_density = to_internal(density if "%" in density else f"{density}%", FRACTION)
    except ValueError:
        raise SettingsError(f"'sparse_infill_density' = {density!r} is not a percentage") from None
    fields = {
        "layer_height": f"{_number(values, 'layer_height')} mm",
        "line_width": f"{_width(values, 'line_width')} mm",
        "wall_loops": int(_number(values, "wall_loops")),
        "top_layers": int(_number(values, "top_shell_layers")),
        "bottom_layers": int(_number(values, "bottom_shell_layers")),
        "infill_pattern": _scalar(values, "sparse_infill_pattern"),
        "infill_density": infill_density,
        "nozzle_temperature": f"{_number(values, 'nozzle_temperature')} °C",
        "bed_temperature": f"{_number(values, BED_TEMPERATURE_KEYS[bed_type])} °C",
        "fan_speed": _number(values, "fan_max_speed") / 100,
        "print_speed": f"{_number(values, 'outer_wall_speed')} mm/s",
    }
    try:
        return PrintSettings(**fields)
    except ValidationError as error:
        raise SettingsError(f"the slicer settings do not fit the schema: {error}") from None
