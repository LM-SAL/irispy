"""
Coordinate transforms for slit-jaw, AIA, SOT and spectrograph cubes.

A raster array is indexed by (scan, step, slit row, wavelength). The WCS takes
pixels in reverse order. The raster axis counts scans. Only its index must
be an integer::

    wavelength pixel ---------------------------> wavelength
    slit row + (step, scan) -> line of sight ---> sky position
               (step, scan) --------------------> exposure midpoint

In reverse, time identifies the scan and step. Projecting the sky direction
onto that slit gives the row. Crops use the full slit width and exposure
duration because a region can overlap an exposure without covering its center.

ASDF can store the full raster WCS. It cannot yet store a sliced raster WCS.
The transforms use these Astropy model operators.

``a | b``
    Pass the outputs of ``a`` to ``b``.
``a & b``
    Run ``a`` on the first inputs and ``b`` on the rest. Return the outputs in that order.
``a + b``, ``a - b``, ``a * b``, ``a / b``
    Both take the same inputs, and the arithmetic is on their outputs.
``Mapping((0, 2, 2))``
    Route the first input once and the third input twice. This lets models share an input.
``Identity(n)``
    Pass ``n`` inputs through unchanged.

In ``value + (test | _within(bounds))``, a test inside the bounds adds zero.
A test outside adds NaN, leaving independent coordinates unchanged.

The lookup tables in ``_table_lookup`` interpolate between frames or steps unless
``method="nearest"`` selects the nearest sample. ``_rows`` uses these tables as the
coefficients of a linear model. Sky coordinates are in arcsec with longitude
wrapped at 180 degrees. Times are in seconds from the reference time.
"""

import operator
from functools import reduce

import numpy as np

import astropy.modeling.models as m
import astropy.units as u
import gwcs
import gwcs.coordinate_frames as cf
from gwcs.geometry import CartesianToSpherical, SphericalToCartesian

from sunpy.coordinates.frames import Helioprojective

from irispy.utils.constants import SLIT_WIDTH

# Match the pixel rounding in ndcube.utils.cube.get_crop_item_from_points.
_PIXEL_TOLERANCE = 5e-7
_FAR = 1e15  # pixels: further out than any index asked of a held lookup table


def _table_lookup(values, name=None, method="linear", *, hold=False):
    """
    Lookup of ``values``, such as the time of each exposure, over pixel indices, out to
    the outer pixel edges.

    Extra nodes at -0.5 and n - 0.5 extend the table to the pixel edges.
    The raster transform checks scan indices before using these tables.

    ``method`` is ``"linear"``, which extrapolates to the edges, or ``"nearest"``, which
    gives every point in a pixel the value of that pixel.

    ``hold`` gives pixels further out the value at the outer edge, not NaN. It is for
    the tables of a world to pixel transform: a NaN pixel breaks a crop whose bounds
    are outside the cube.
    """
    if method == "nearest":
        table = np.pad(values, 1, mode="edge")
    else:
        # Odd reflection extrapolates linearly to pixels -1 and n; averaging each with its
        # neighbor moves those nodes to the pixel edges.
        table = np.pad(values, 1, mode="reflect", reflect_type="odd")
        for axis in range(table.ndim):
            nodes = np.moveaxis(table, axis, 0)
            nodes[0] = (nodes[0] + nodes[1]) / 2
            nodes[-1] = (nodes[-1] + nodes[-2]) / 2
    points = [np.r_[-0.5, np.arange(n), n - 0.5] for n in values.shape]
    if hold:
        table = np.pad(table, 1, mode="edge")
        points = [np.r_[-_FAR, nodes, _FAR] for nodes in points]
    tabular = (m.Tabular1D, m.Tabular2D)[values.ndim - 1]
    return tabular(
        tuple(nodes * u.pix for nodes in points), table, method=method, bounds_error=False, fill_value=np.nan, name=name
    )


def _rows(tables, offset=None, *, index=1, names=None, **lookup):
    """
    The model ``offset[row] + a * tables[0][row] + b * tables[1][row] + ...`` of the
    inputs ``(a, b, ..., *row)``, from lookup tables over the last ``index`` inputs,
    such as the frame of a slit-jaw cube.

    ``names`` name the lookups, that of ``offset`` first, and ``lookup`` goes to
    ``_table_lookup``.
    """
    count = len(tables)
    n_inputs = count + index
    # ``row | lookup`` is the value of a table at the row that the last inputs give
    row = m.Mapping(tuple(range(count, n_inputs)), n_inputs=n_inputs)
    names = iter(names or [None] * (count + 1))
    terms = [] if offset is None else [row | _table_lookup(offset, name=next(names), **lookup)]
    terms += [
        m.Mapping((k,), n_inputs=n_inputs) * (row | _table_lookup(table, name=next(names), **lookup))
        for k, table in enumerate(tables)
    ]
    return reduce(operator.add, terms)


def _sky_and_time_frames(observer, obstime, start, sky_axes):
    """
    The output frames of the gWCS: the helioprojective longitude and latitude that
    ``observer`` sees at ``obstime``, in arcsec, on the world axes ``sky_axes``, and on
    the axis after them the time, in seconds from ``start``.
    """
    celestial = cf.CelestialFrame(
        axes_order=sky_axes,
        unit=(u.arcsec, u.arcsec),
        reference_frame=Helioprojective(observer=observer, obstime=obstime),
        axis_physical_types=["custom:pos.helioprojective.lon", "custom:pos.helioprojective.lat"],
        axes_names=("Longitude", "Latitude"),
    )
    temporal = cf.TemporalFrame(start, unit=(u.s,), axes_order=(sky_axes[1] + 1,), axes_names=("Time (UTC)",))
    return celestial, temporal


def _tangent_basis(longitude, latitude):
    """
    Return the pointing vector and the east and north unit vectors in its tangent plane.
    """
    lon, lat = np.deg2rad(longitude / 3600), np.deg2rad(latitude / 3600)
    toward = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)
    east = np.stack([-np.sin(lon), np.cos(lon), np.zeros_like(lon)], axis=-1)
    north = np.stack([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)], axis=-1)
    return toward, np.stack([east, north], axis=-2)


def _time_models(t_obs):
    """
    Convert exposure indices to seconds since the first exposure and back.
    """
    temporal = _table_lookup((t_obs - t_obs[0]).to_value(u.s) * u.s)
    if len(t_obs) > 1:
        # A time before the first frame or after the last gives a frame outside the cube, as from a FITS WCS
        to_frame = temporal.inverse
        to_frame.fill_value = None
    else:
        # The times of one frame do not invert: any time is that frame
        to_frame = m.Multiply(0 * u.pix / u.s)
    return temporal, to_frame


def _time_to_raster(seconds, start, filenames=None):
    """
    Map detector times to steps and scans without interpolating across scans.
    """
    # Reversed V34 scans have decreasing times along the step axis.
    order = seconds.argsort(axis=None)
    times = seconds.ravel()[order]
    raster, step = np.unravel_index(order, seconds.shape)
    conflicts = np.flatnonzero((np.diff(times.value) <= 0) | (np.diff(raster) < 0))
    if conflicts.size:
        i = conflicts[0]
        reason = "Duplicate detector time" if times[i] == times[i + 1] else "Overlapping raster scans"

        def exposure(index):
            scan = raster[index]
            source = f" ({filenames[scan]})" if filenames is not None else ""
            return f"scan {scan}{source}, step {step[index]}"

        msg = (
            f"{reason} at {exposure(i)} and {exposure(i + 1)}. "
            "Each exposure must have a unique time and scans must not overlap."
        )
        raise ValueError(msg)

    def lookup(values, method="nearest"):
        return m.Tabular1D(times, values, method=method, bounds_error=False, fill_value=np.nan)

    # Test the nearest scan's time bounds because even a constant raster index can round off during interpolation.
    first = lookup(seconds.min(axis=1)[raster])
    last = lookup(seconds.max(axis=1)[raster])
    after_start = (m.Identity(1) - first) | _within([0, np.inf] * u.s)
    before_end = (last - m.Identity(1)) | _within([0, np.inf] * u.s)
    within = after_start + before_end
    to_step = lookup(step * u.pix, "linear") + within
    to_scan = lookup(raster * u.pix) + within
    inverse = m.Mapping((0, 0)) | to_step & to_scan

    # A midpoint converted to Time and back by TemporalFrame can move by a few picoseconds.
    returned = (start + times - start).sec
    changed = returned != times.value
    if not changed.any():
        return inverse
    # Put zero correction at the adjacent floats so only the exact returned value moves.
    other = returned[changed]
    points = np.column_stack((np.nextafter(other, -np.inf), other, np.nextafter(other, np.inf)))
    offsets = np.zeros_like(points)
    offsets[:, 1] = times.value[changed] - other
    correction = m.Tabular1D(
        points.ravel() * u.s, offsets.ravel() * u.s, method="nearest", bounds_error=False, fill_value=0
    )
    return (m.Identity(1) + correction) | inverse


def _create_sji_gwcs(pc_table, crval_table, crpix, cdelt, t_obs):
    """
    The gWCS of a slit-jaw, AIA or SOT cube, from the pixels ``(x, y, frame)`` to the
    helioprojective longitude and latitude and the time.

    Each frame has a FITS WCS of its own: a TAN projection about the pointing of the
    frame (Calabretta & Greisen 2002, A&A 395, 1077). The gWCS gives the sky positions
    of that WCS. The file records the pointing (``XCENIX``, ``YCENIX``) and the ``PC``
    matrix of every frame: ``crval_table``, of shape (frame, 2) in arcsec, and
    ``pc_table``, of shape (frame, 2, 2). So each name below with ``[frame]`` is a lookup
    table with a row for each frame. ``crpix`` is the reference pixel, counted from 0,
    ``cdelt`` the plate scales in arcsec and ``t_obs`` the time of each frame.

    **Pixel to sky**, in three steps:

    1. Where the pixel is on the plane of the projection. A TAN projection draws the
       image on the plane that touches the sky sphere, of radius 1, at the pointing.
       The linear part of the FITS WCS puts a pixel at ``(X, Y)`` on that plane: its
       distances east and north of the pointing (toward greater longitude and
       latitude). ``CDELT`` gives them in arcsec, and in radians they are lengths on
       the plane. FITS scales row i of ``PC`` by ``CDELT`` i::

           (X, Y) = to_plane[frame] @ (pixel - crpix)

           to_plane = | CDELT1 * PC1_1    CDELT1 * PC1_2 |
                      | CDELT2 * PC2_1    CDELT2 * PC2_2 |

    2. Where that point is in space, from the observer at the center of the sphere::

           direction = toward[frame] + X * east[frame] + Y * north[frame]

       ``toward`` is the unit vector from the observer to the pointing, at longitude
       ``lon`` and latitude ``lat``, and ``east`` and ``north`` are the unit vectors
       along the plane. The first axis of the three points to longitude and latitude
       0, the second to longitude 90 degrees and the third to the north pole::

           toward = (cos(lat) * cos(lon), cos(lat) * sin(lon), sin(lat))
           east = (-sin(lon), cos(lon), 0)
           north = (-sin(lat) * cos(lon), -sin(lat) * sin(lon), cos(lat))

    3. The sky position is the direction to that point, whatever its distance::

           longitude = arctan2(direction[1], direction[0])
           latitude = arctan2(direction[2], hypot(direction[0], direction[1]))

    Steps 1 and 2 together are linear in the pixel, so lookup tables can hold them::

        direction = origin[frame] + x * per_x[frame] + y * per_y[frame]

    ``per_x`` and ``per_y`` are the change of the direction for one pixel along x and
    y, and ``origin`` is the direction of pixel (0, 0). Each has three components, so
    there are nine tables, named ``origin_k``, ``per_x_k`` and ``per_y_k`` for component
    ``k``. Between frames, the tables and the time are interpolated.
    astropy's own TAN and rotation models take one
    pointing, not one for each frame.

    **World to pixel.** The time gives the frame, and the sky position a unit vector
    ``d``, by step 3 backward. The plane of the frame is every point with
    ``point @ toward = 1``, so the line from the observer along ``d`` meets it at
    ``d / (d @ toward)``. Then steps 2 and 1 backward::

        X = (d @ east[frame]) / (d @ toward[frame])
        Y = (d @ north[frame]) / (d @ toward[frame])
        pixel = crpix + inverse(to_plane[frame]) @ (X, Y)

    Between frames this is within 1e-4 pixel of the inverse of the forward transform,
    as the tables of each direction are interpolated on their own. A time outside the
    cube gives a frame outside it, with the tables of the nearest frame, so that a crop
    with such a bound is clipped to the data.
    """
    # Step 2: the unit vectors at the pointing of each frame, each (frame, 3)
    toward, east_north = _tangent_basis(*crval_table.T)
    # Step 1: (frame, 2, 2), from arcsec to radians
    to_plane = np.deg2rad(pc_table * cdelt[:, np.newaxis] / 3600)
    # Steps 1 and 2 as one. per_pixel[frame, j] = to_plane[frame, 0, j] * east + to_plane[frame, 1, j] * north is
    # per_x at j = 0 and per_y at j = 1, and (frame, 2, 3) in all.
    per_pixel = np.swapaxes(to_plane, 1, 2) @ east_north
    origin = toward - crpix @ per_pixel
    # Component k of the direction, from its three tables
    direction = [
        _rows(
            list(per_pixel[..., k].T / u.pix),
            origin[:, k] * u.one,
            names=(f"origin_{k}", f"per_x_{k}", f"per_y_{k}"),
        )
        for k in range(3)
    ]
    start_time = t_obs[0]
    temporal, to_frame = _time_models(t_obs)
    # (x, y, frame) to (lon, lat, time): each component of the direction takes (x, y, frame) and the time takes
    # the frame. CartesianToSpherical is step 3.
    forward_transform = (
        m.Mapping((0, 1, 2) * 3 + (2,))
        | (direction[0] & direction[1] & direction[2] | CartesianToSpherical(wrap_lon_at=180)) & temporal
    )
    # World to pixel. ``to_pixel[frame, k]`` is ``inverse(to_plane)[k, 0] * east + inverse(to_plane)[k, 1] * north``,
    # so ``pixel[k]`` is one division of two sums: ``crpix[k] + (d @ to_pixel[frame, k]) / (d @ toward[frame])``
    to_pixel = np.linalg.inv(to_plane) @ east_north
    # A frame outside the cube takes the tables of the nearest frame
    pixel = [
        _rows(list(to_pixel[:, k].T * u.pix), hold=True) / _rows(list(toward.T * u.one), hold=True)
        | m.Shift(crpix[k] * u.pix)
        for k in range(2)
    ]
    # (lon, lat, time) to (d, frame), then each pixel coordinate takes (d, frame) and the frame passes through
    forward_transform.inverse = (
        SphericalToCartesian(wrap_lon_at=180) & to_frame
        | m.Mapping((0, 1, 2, 3, 0, 1, 2, 3, 3))
        | pixel[0] & pixel[1] & m.Identity(1)
    )
    output_frame = cf.CompositeFrame(_sky_and_time_frames("earth", start_time, start_time, (0, 1)))
    input_frame = cf.CoordinateFrame(
        axes_order=(0, 1, 2),
        naxes=3,
        axes_names=("image x", "image y", "frame"),
        axes_type=["PIXEL", "PIXEL", "PIXEL"],
        unit=(u.pix, u.pix, u.pix),
    )
    return gwcs.WCS(forward_transform, input_frame=input_frame, output_frame=output_frame)


def _within(bounds):
    """
    Return a model that adds zero inside the bounds and NaN outside.
    """
    return m.Tabular1D(bounds, np.zeros(bounds.size) * u.pix, bounds_error=False, fill_value=np.nan)


def _slit_coverage(header, slit_geometry, exposure_time, corners):
    """
    Return a boolean mask of slit pixels that touch the sky region in each exposure.

    ``corners`` are the ordered vertices of a convex region in the raster's
    helioprojective frame. Great-circle edges project to straight lines in each
    exposure's TAN plane. A missing pointing or zero exposure covers no pixels.
    """
    x, y, dx, dy = slit_geometry
    rays = corners.cartesian.xyz.value
    if not np.isfinite(rays).all():
        msg = "A region requires finite sky coordinates at every corner."
        raise ValueError(msg)
    covered = np.zeros((len(x), header["NAXIS2"]), dtype=bool)
    valid = np.isfinite(x) & np.isfinite(y) & (exposure_time > 0 * u.s)
    toward, basis = _tangent_basis(x[valid], y[valid])
    depth = toward @ rays
    # Only rays meeting the plane in front of the observer can reach the slit.
    depth[depth <= 0] = np.nan
    plane = (basis @ rays) / depth[:, None, :] * u.rad.to(u.arcsec)
    east, north = np.moveaxis(plane, 1, 0)

    # Resolve the corners along the slit in pixels and across it in arcsec.
    dx, dy = dx[valid, None], dy[valid, None]
    scale = np.hypot(dx, dy)
    rows = header["CRPIX2"] - 1 + (east * dx + north * dy) / scale**2
    across = (east * dy - north * dx) / scale
    half_width = SLIT_WIDTH.to_value(u.arcsec) / 2 + _PIXEL_TOLERANCE * scale

    # The clipped polygon ends at a corner inside the slit or an edge crossing a slit side.
    inside = np.abs(across) <= half_width
    candidates = [np.where(inside, rows, np.nan)]
    delta_rows = np.roll(rows, -1, axis=1) - rows
    delta_across = np.roll(across, -1, axis=1) - across
    for side in (-half_width, half_width):
        fraction = np.divide(side - across, delta_across, out=np.full_like(across, np.nan), where=delta_across != 0)
        candidates.append(np.where((fraction >= 0) & (fraction <= 1), rows + fraction * delta_rows, np.nan))
    candidates = np.column_stack(candidates)
    first = np.fmin.reduce(candidates, axis=1, initial=np.inf) - _PIXEL_TOLERANCE
    last = np.fmax.reduce(candidates, axis=1, initial=-np.inf) + _PIXEL_TOLERANCE
    edges = np.arange(header["NAXIS2"] + 1) - 0.5
    covered[valid] = (edges[1:] >= first[:, None]) & (edges[:-1] <= last[:, None])
    return covered


def _slit_row(toward, per_row, ref):
    """
    Recover the slit row from the sky direction, step and scan.

    Interpolate the vectors before inverting so a fractional step uses the same slit as
    the forward transform.

    A ray meets the slit plane where a multiple of d equals toward + offset * per_row +
    distance * across. Solve for the row offset and distance in slit half-widths with
    scalar triple products (Cramer's rule).
    """
    across = np.cross(toward, per_row)
    length = np.linalg.norm(across, axis=-1, keepdims=True)
    np.divide(across, length, out=across, where=length != 0)
    # Scale the normal to one slit half-width plus the local pixel roundoff allowance.
    across *= SLIT_WIDTH.to_value(u.rad) / 2 + _PIXEL_TOLERANCE * length
    vectors = (toward * u.one, per_row / u.pix, across * u.one)
    tables = reduce(operator.and_, [_table_lookup(v) for vec in vectors for v in np.moveaxis(vec, -1, 0)])
    # The three components of each of d, toward, per_row and across, in that order.
    d, center, along, normal = (
        [m.Mapping((i,), n_inputs=12) for i in range(start, start + 3)] for start in (0, 3, 6, 9)
    )

    def triple(a, b):
        # d dot (a cross b)
        return (
            d[0] * (a[1] * b[2] - a[2] * b[1]) + d[1] * (a[2] * b[0] - a[0] * b[2]) + d[2] * (a[0] * b[1] - a[1] * b[0])
        )

    denominator = triple(along, normal)
    offset = triple(normal, center) / denominator
    distance = triple(center, along) / denominator
    # An antipodal ray has the same ratios but meets the plane behind the observer.
    in_front = denominator | _within([0, np.inf] / u.pix)
    in_slit = distance | _within([-1, 1] * u.one)
    row = (offset | m.Shift(ref * u.pix)) + in_front + in_slit
    return m.Mapping((0, 1, 2) + (3, 4) * 9) | m.Identity(3) & tables | row


def _raster_index(count):
    """
    Return the scan index at integer pixels and NaN between scans.

    A detector time can locate a step within one scan. Allowing both indices to vary
    continuously would give the same time to many pairs of indices.
    """
    index = m.Identity(1)
    nearest = _table_lookup(np.arange(count) * u.pix, method="nearest")
    # Only a measured scan has zero distance from its nearest index.
    valid = (index - nearest) | _within([0] * u.pix)
    return index + valid


def _create_raster_gwcs(header, slit_geometry, t_obs, observer, *, filenames=None):
    """
    The gWCS of one window, from (wavelength pixel, slit row, step, raster) to
    wavelength, helioprojective longitude and latitude, and detector time.

    Each exposure is one line in the TAN plane of its pointing. As for the slit-jaw
    images, a row offset s from the reference pixel gives a direction in space::

        direction = toward + s * per_row

    Time selects a step and an integer scan even at a repeated position. The
    sky direction d meets the tangent plane at d / (d @ toward). Its component along
    the slit gives the row offset and its perpendicular component must lie within
    the slit. Missing pointing leaves the wavelength and time transforms intact.
    """
    # The lookup axes are in pixel order (step, raster), opposite to the data.
    x, y, dx, dy = (v.T for v in slit_geometry)
    ref = header["CRPIX2"] - 1
    # The FITS date survives ASDF serialization exactly. Exposure midpoints can have sub-ns fractions.
    start = observer.obstime
    # Match TemporalFrame's TimeDelta.sec, which converts the two parts of the date separately.
    seconds = (t_obs - start).sec * u.s
    temporal = _table_lookup(seconds.T)
    to_exposure = _time_to_raster(seconds, start, filenames)
    missing = np.isnan(x) | np.isnan(y)
    # A NaN in a linear table also spoils the preceding valid center. Mask the step
    # separately wherever either endpoint of the interpolation is missing.
    sky_indices = m.Identity(2)
    if missing.any():
        mask = _table_lookup(missing.astype(float) * u.one) | _within([0] * u.one)
        sky_indices = sky_indices + (mask | m.Mapping((0, 0)))
        x, y = np.nan_to_num(x), np.nan_to_num(y)

    toward, east_north = _tangent_basis(x, y)
    to_plane = np.deg2rad(np.stack((dx, dy), axis=-1) / 3600)
    per_row = np.einsum("...i,...ij->...j", to_plane, east_north)
    origin = toward - ref * per_row
    direction = [_rows([per_row[..., k] / u.pix], origin[..., k] * u.one, index=2) for k in range(3)]
    sky = (
        m.Identity(1) & sky_indices
        | m.Mapping((0, 1, 2) * 3)
        | direction[0] & direction[1] & direction[2]
        | CartesianToSpherical(wrap_lon_at=180)
    )
    # Pass only integer scans to both tables so they interpolate along steps alone.
    spatial_time = m.Identity(2) & _raster_index(t_obs.shape[0]) | m.Mapping((0, 1, 2, 1, 2)) | sky & temporal

    spatial_time.inverse = (
        SphericalToCartesian(wrap_lon_at=180) & to_exposure
        | m.Mapping((0, 1, 2, 3, 4, 3, 4))
        | m.Identity(3) & sky_indices & m.Identity(2)
        | _slit_row(toward, per_row, ref) & m.Identity(2)
    )

    # The VOUnit spelling used by gWCS deprecates Angstrom.
    unit = u.Quantity(1, header["CUNIT1"]).to(u.nm)
    # Shift in pixels first so cutouts sharing a wavelength grid give identical wavelengths.
    spectral = m.Shift((1 - header["CRPIX1"]) * u.pix) | m.Linear1D(
        slope=header["CDELT1"] * unit / u.pix,
        intercept=header["CRVAL1"] * unit,
    )
    wavelength = cf.SpectralFrame(axes_order=(0,), unit=u.nm, axes_names=("wavelength",))
    frames = _sky_and_time_frames(observer, observer.obstime, start, (1, 2))
    pixels = cf.CoordinateFrame(
        naxes=4,
        axes_order=(0, 1, 2, 3),
        axes_names=("wavelength", "slit row", "step", "raster"),
        axes_type=["PIXEL"] * 4,
        unit=(u.pix,) * 4,
    )
    wcs = gwcs.WCS(spectral & spatial_time, input_frame=pixels, output_frame=cf.CompositeFrame([wavelength, *frames]))
    wcs.array_shape = (*t_obs.shape, header["NAXIS2"], header["NAXIS1"])
    return wcs
