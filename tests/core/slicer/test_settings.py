"""Resolving slicer settings: nozzle variants, filament slots, overrides, schema conversion."""

import pytest

from fea3d.core.slicer.settings import SettingsError, SlicerSettings, print_settings


def test_variant_is_read_from_extruder_and_nozzle_type(variant_settings):
    assert SlicerSettings(variant_settings).variant == "Direct Drive High Flow"
    assert SlicerSettings(variant_settings).warnings == []
    assert SlicerSettings(variant_settings).filament_count == 2


def test_resolved_matches_what_the_gcode_config_block_shows(variant_settings):
    resolved = SlicerSettings(variant_settings).resolved()
    assert resolved["outer_wall_speed"] == "300"
    assert resolved["print_extruder_variant"] == "Direct Drive High Flow"
    assert resolved["machine_max_speed_x"] == ["1000", "400"]
    assert resolved["nozzle_temperature"] == ["230", "260"]  # one value per filament
    assert resolved["filament_self_index"] == ["1", "2"]
    assert resolved["fan_max_speed"] == ["100", "40"]  # not per variant: unchanged
    assert resolved["some_future_setting"] == ["a", "b", "c"]  # unknown: kept as is
    assert resolved.keys() == variant_settings.keys()


def test_filament_values_are_picked_for_the_slot(variant_settings):
    settings = SlicerSettings(variant_settings)
    petg = settings.for_filament(2)
    assert petg["nozzle_temperature"] == "260"
    assert petg["textured_plate_temp"] == "70"
    assert petg["filament_type"] == "PETG"
    assert petg["outer_wall_speed"] == "300"
    assert petg["nozzle_diameter"] == ["0.4"]  # printer setting: not a filament list
    with pytest.raises(SettingsError, match="filament 3 does not exist"):
        settings.for_filament(3)


def test_overrides_apply_in_order(variant_settings):
    values = SlicerSettings(variant_settings).effective(
        1, {"wall_loops": "3", "sparse_infill_density": "40%"}, {"wall_loops": "5"}
    )
    assert values["wall_loops"] == "5"
    assert values["sparse_infill_density"] == "40%"


def test_as_many_filaments_as_variants_is_not_ambiguous(variant_settings):
    # 3 filaments and 3 variants: fan_max_speed (per filament) and outer_wall_speed (per
    # variant) both have 3 values, but only the second may be reduced to one.
    variant_settings["filament_type"] = ["PLA", "PETG", "TPU"]
    variant_settings["filament_settings_id"] = ["a", "b", "c"]
    variant_settings["fan_max_speed"] = ["100", "40", "60"]
    variant_settings["filament_extruder_variant"] = variant_settings["print_extruder_variant"] * 3
    variant_settings["nozzle_temperature"] = [str(t) for t in range(9)]
    resolved = SlicerSettings(variant_settings).resolved()
    assert resolved["fan_max_speed"] == ["100", "40", "60"]  # filament list, not variants
    assert resolved["outer_wall_speed"] == "300"
    assert resolved["nozzle_temperature"] == ["1", "4", "7"]


def test_files_without_variants_pass_through():
    orca = {"outer_wall_speed": "200", "nozzle_temperature": ["220", "250"]}
    settings = SlicerSettings(orca)
    assert settings.variant is None
    assert settings.warnings == []
    assert settings.resolved() == orca


def test_two_extruders_are_left_unresolved_with_a_warning(variant_settings):
    variant_settings["extruder_type"] = ["Direct Drive", "Direct Drive"]
    variant_settings["nozzle_volume_type"] = ["Standard", "High Flow"]
    settings = SlicerSettings(variant_settings)
    assert settings.variant is None
    assert settings.resolved()["outer_wall_speed"] == ["200", "300", "320"]
    assert "not resolved" in settings.warnings[0]


def test_print_settings_from_effective_values(variant_settings):
    settings = SlicerSettings(variant_settings)
    schema = print_settings(settings.effective(2, {"sparse_infill_density": "40%"}))
    assert schema.layer_height == 0.2
    assert schema.line_width == 0.42
    assert (schema.wall_loops, schema.top_layers, schema.bottom_layers) == (2, 5, 3)
    assert schema.infill_pattern == "gyroid"
    assert schema.infill_density == pytest.approx(0.4)
    assert schema.nozzle_temperature == 260
    assert schema.bed_temperature == 70
    assert schema.fan_speed == pytest.approx(0.4)
    assert schema.print_speed == 300


def test_print_settings_details(variant_settings):
    values = SlicerSettings(variant_settings).for_filament(1)
    assert print_settings({**values, "line_width": "105%"}).line_width == pytest.approx(0.42)
    assert print_settings({**values, "sparse_infill_density": "15"}).infill_density == 0.15
    hot = print_settings({**values, "curr_bed_type": "High Temp Plate"})
    assert hot.bed_temperature == 55

    with pytest.raises(SettingsError, match="unknown plate type"):
        print_settings({**values, "curr_bed_type": "Glass"})
    with pytest.raises(SettingsError, match="no 'layer_height'"):
        print_settings({k: v for k, v in values.items() if k != "layer_height"})
    with pytest.raises(SettingsError, match="still has 2 values"):
        print_settings({**values, "outer_wall_speed": ["200", "300"]})
    with pytest.raises(SettingsError, match="not a number"):
        print_settings({**values, "wall_loops": "two"})
    with pytest.raises(SettingsError, match="not a percentage"):
        print_settings({**values, "sparse_infill_density": "lots"})
    with pytest.raises(SettingsError, match="do not fit the schema"):
        print_settings({**values, "layer_height": "-0.2"})
