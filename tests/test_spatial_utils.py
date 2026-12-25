"""Tests for podaac.subsetter.utils.spatial_utils"""

import numpy as np
import pytest
import xarray as xr
from shapely import wkt

from podaac.subsetter.utils import spatial_utils

LON, LAT = np.meshgrid(np.linspace(10.0, 20.0, 5), np.linspace(-5.0, 5.0, 4))


@pytest.mark.parametrize(
    "lon, lat",
    [
        (LON, LAT),
        (LON[::-1], LAT[::-1]),
        (LON[:, ::-1], LAT[:, ::-1]),
        (LON[::-1, ::-1], LAT[::-1, ::-1]),
        # Skewed swath whose area has the wrong sign if the closing edge is left out
        (np.array([[100.0, 101.0], [100.0, 101.0]]), np.array([[0.0, 50.0], [1.0, 51.0]])),
    ],
)
def test_create_geospatial_bounds_is_counter_clockwise(lon, lat):
    """The polygon must be counterclockwise whichever way the swath was scanned."""
    dataset = xr.Dataset({"lon": (("y", "x"), lon), "lat": (("y", "x"), lat)})

    polygon = wkt.loads(spatial_utils.create_geospatial_bounds(dataset, ["lon"], ["lat"]))

    assert polygon.is_valid
    assert polygon.exterior.is_ccw
    assert set(polygon.exterior.coords) == {
        (lon[0, 0], lat[0, 0]),
        (lon[-1, 0], lat[-1, 0]),
        (lon[-1, -1], lat[-1, -1]),
        (lon[0, -1], lat[0, -1]),
    }


def test_create_geospatial_bounds_ignores_scaled_fill_value():
    """An empty corner must not turn into a coordinate when the fill value is scaled."""
    fill = -2147483647
    attrs = {"_FillValue": fill, "scale_factor": 1e-05}
    lon = np.round(LON * 1e5).astype("int32")
    lat = np.round(LAT * 1e5).astype("int32")
    lon[0, 0] = lat[0, 0] = fill
    dataset = xr.Dataset({"lon": (("y", "x"), lon, attrs), "lat": (("y", "x"), lat, attrs)})

    assert spatial_utils.create_geospatial_bounds(dataset, ["lon"], ["lat"]) is None


def test_get_east_west_lon_applies_scale_factor():
    """Longitudes stored as scaled integers must be compared in degrees."""
    fill = -2147483647
    lon = np.array([[340.5, 350.25], [np.nan, 355.75]])
    stored = np.round(np.nan_to_num(lon) * 1e5).astype("int32")
    stored[1, 0] = fill
    dataset = xr.Dataset({"lon": (("y", "x"), stored, {"_FillValue": fill, "scale_factor": 1e-05})})

    eastmost, westmost = spatial_utils.get_east_west_lon(dataset, "lon")

    assert eastmost == pytest.approx(-4.25)
    assert westmost == pytest.approx(-19.5)
