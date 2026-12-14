"""Tests for earthdata-varinfo helpers in variables_utils."""
import logging
from unittest import mock

from podaac.subsetter.utils import variables_utils


def test_varinfo_failure_returns_empty_set(caplog):
    """A varinfo failure is logged and results in an empty set."""
    with mock.patch("varinfo.VarInfoFromNetCDF4", side_effect=RuntimeError("boom")):
        with caplog.at_level(logging.WARNING):
            result = variables_utils.get_varinfo_required_variables(
                "missing.nc", ["/var"], {"/var"}
            )

    assert result == set()
    assert "resolution failed" in caplog.text


def test_varinfo_missing_file_returns_empty_set():
    """A nonexistent granule fails soft."""
    result = variables_utils.get_varinfo_required_variables(
        "does_not_exist.nc", {"/var"}, {"/var"}
    )
    assert result == set()


def test_varinfo_results_filtered_to_existing_variables():
    """Only variables present in the tree are returned."""
    fake = mock.Mock()
    fake.get_required_variables.return_value = {"/var", "/var_bounds", "/not_in_tree"}
    with mock.patch("varinfo.VarInfoFromNetCDF4", return_value=fake):
        result = variables_utils.get_varinfo_required_variables(
            "f.nc", ["/var"], {"/var", "/var_bounds"}
        )
    assert result == {"/var", "/var_bounds"}


def _write_tempo_like_granule(path):
    """Grouped granule shaped like a TEMPO HCHO product, with no short_name metadata."""
    import netCDF4 as nc
    import numpy as np

    with nc.Dataset(path, "w") as ds:
        ds.createDimension("x", 3)
        for name in ("product", "support_data", "geolocation"):
            ds.createGroup(name)
        for group, names in {
            "product": ["vertical_column", "main_data_quality_flag"],
            "support_data": ["eff_cloud_fraction", "terrain_height"],
            "geolocation": ["solar_zenith_angle", "latitude"],
        }.items():
            for name in names:
                ds[group].createVariable(name, "f4", ("x",))[:] = np.arange(3)


_TEMPO_VARS = {
    "/product/vertical_column",
    "/product/main_data_quality_flag",
    "/support_data/eff_cloud_fraction",
    "/support_data/terrain_height",
    "/geolocation/solar_zenith_angle",
    "/geolocation/latitude",
}
_OVERRIDE_ANCILLARY = {
    "/product/main_data_quality_flag",
    "/support_data/eff_cloud_fraction",
    "/geolocation/solar_zenith_angle",
}


def test_varinfo_config_override_applies_with_short_name(tmp_path):
    """The imagenator config adds ancillary variables when the collection short name matches."""
    granule = str(tmp_path / "granule.nc")
    _write_tempo_like_granule(granule)

    result = variables_utils.get_varinfo_required_variables(
        granule, ["/product/vertical_column"], _TEMPO_VARS, short_name="TEMPO_HCHO_L2"
    )

    assert _OVERRIDE_ANCILLARY <= result
    assert "/support_data/terrain_height" not in result


def test_varinfo_config_override_applies_to_nrt_short_name(tmp_path):
    """The config also matches the near-real-time collection (_NRT suffix)."""
    granule = str(tmp_path / "granule.nc")
    _write_tempo_like_granule(granule)

    result = variables_utils.get_varinfo_required_variables(
        granule, ["/product/vertical_column"], _TEMPO_VARS, short_name="TEMPO_HCHO_L2_NRT"
    )

    assert _OVERRIDE_ANCILLARY <= result


def test_varinfo_config_override_ignored_without_matching_short_name(tmp_path):
    """No short name, or a different collection, means the config override does not apply."""
    granule = str(tmp_path / "granule.nc")
    _write_tempo_like_granule(granule)

    for short_name in (None, "TEMPO_NO2_L2", "TEMPO_HCHO_L2_V04", "SOME_OTHER_COLLECTION"):
        result = variables_utils.get_varinfo_required_variables(
            granule, ["/product/vertical_column"], _TEMPO_VARS, short_name=short_name
        )
        assert not result & _OVERRIDE_ANCILLARY, short_name


def test_varinfo_short_name_and_config_passed_to_varinfo():
    """short_name and the imagenator config file are handed to VarInfoFromNetCDF4."""
    fake = mock.Mock()
    fake.get_required_variables.return_value = set()
    with mock.patch("varinfo.VarInfoFromNetCDF4", return_value=fake) as varinfo_cls:
        variables_utils.get_varinfo_required_variables("f.nc", ["/var"], {"/var"}, short_name="MY_COLLECTION")

    _, kwargs = varinfo_cls.call_args
    assert kwargs["short_name"] == "MY_COLLECTION"
    assert kwargs["config_file"].endswith("l2ss_config_imagenator.json")


def _subset_tempo(data_dir_granule, output, **kwargs):
    import numpy as np
    from podaac.subsetter import subset

    subset.subset(
        file_to_subset=data_dir_granule,
        bbox=np.array(((-140, -120), (30, 50))),
        output_file=output,
        variables=["product/vertical_column"],
        **kwargs,
    )


def _output_variables(path):
    import netCDF4 as nc

    found = set()

    def walk(group, prefix=""):
        found.update(f"{prefix}/{name}" for name in group.variables)
        for name, sub in group.groups.items():
            walk(sub, f"{prefix}/{name}")

    with nc.Dataset(path) as ds:
        walk(ds)
    return found


def test_subset_varinfo_is_opt_in(tmp_path):
    """Varinfo only runs for a variable subset when use_varinfo is set."""
    from os.path import dirname, join, realpath

    granule = join(dirname(realpath(__file__)), "data", "TEMPO_HCHO_L2_V01_20240110T170237Z_S005G08.nc")

    default_out = str(tmp_path / "default.nc")
    enabled_out = str(tmp_path / "enabled.nc")
    with mock.patch.object(
        variables_utils, "get_varinfo_required_variables", wraps=variables_utils.get_varinfo_required_variables
    ) as spy:
        _subset_tempo(granule, default_out)
        assert spy.call_count == 0

        _subset_tempo(granule, enabled_out, use_varinfo=True, short_name="TEMPO_HCHO_L2")
        assert spy.call_count == 1
        assert spy.call_args.kwargs["short_name"] == "TEMPO_HCHO_L2"

    default_vars = _output_variables(default_out)
    enabled_vars = _output_variables(enabled_out)

    assert not default_vars & _OVERRIDE_ANCILLARY
    assert "/geolocation/latitude_bounds" not in default_vars
    assert _OVERRIDE_ANCILLARY <= enabled_vars
    assert {"/geolocation/latitude_bounds", "/geolocation/longitude_bounds"} <= enabled_vars
