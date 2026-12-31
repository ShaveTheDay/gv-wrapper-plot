"""GVPlot: a param-based wrapper around GeoViews for plotting GeoDataFrames.

``GVPlot`` turns a GeoDataFrame into a GeoViews overlay (points, lines and
polygons on a tile basemap), optionally split by a category column, with
hover tooltips and tap popups.

Importing this module calls ``gv.extension("bokeh", inline=True)``. That
loads the Bokeh plotting backend for GeoViews and HoloViews and, in a
notebook, embeds bokeh.js in the page so that nothing is fetched from a CDN.
The call is kept on purpose (review finding R-10): callers do not need to
load the extension themselves.

HoloViews 1.19 or newer is required (it introduced the ``hover_tooltips``
option and ``Selection1D(popup=...)``, which ``GVPlot`` relies on). Importing
this module with an older HoloViews raises ``ImportError``.
"""

import re
import copy
import shapely
import weakref
import datetime
import warnings
import functools

import param

import numpy as np
import pandas as pd
import colorcet as cc
import geoviews as gv
import holoviews as hv
import geopandas as gpd
import cartopy.crs as ccrs

from typing import Any
from collections.abc import Iterator
from html import escape
from geoviews import dim, opts
from bokeh.models import Div, HoverTool
from geoviews.operation import project_path
from holoviews.core.util import datetime_types, dimension_sanitizer
from holoviews.plotting.bokeh.styles import validate as _validate_style

_MIN_HOLOVIEWS_VERSION: tuple[int, int] = (1, 19)


def _parse_major_minor(version: str) -> tuple[int, int] | None:
    """Extract ``(major, minor)`` from a version string.

    Parameters
    ----------
    version : str
        A version string such as ``'1.22.1'`` or ``'1.19.0rc1'``.

    Returns
    -------
    tuple[int, int] or None
        The leading ``major.minor`` as integers, or ``None`` when the string
        does not start with one.
    """
    match = re.match(r"(\d+)\.(\d+)", version)
    if not match:
        return None
    return (int(match.group(1)), int(match.group(2)))


def _check_holoviews_version(version: str) -> None:
    """Raise ``ImportError`` when *version* is older than the supported minimum.

    A version string that cannot be parsed is let through: a development or
    vendor build with an unusual version must not be blocked from importing.

    Parameters
    ----------
    version : str
        The installed HoloViews version, normally ``holoviews.__version__``.

    Raises
    ------
    ImportError
        If *version* parses to a release older than ``_MIN_HOLOVIEWS_VERSION``.
    """
    parsed = _parse_major_minor(version)
    if parsed is not None and parsed < _MIN_HOLOVIEWS_VERSION:
        required = ".".join(str(part) for part in _MIN_HOLOVIEWS_VERSION)
        raise ImportError(
            f"gvplot requires holoviews >= {required}; found holoviews {version}. "
            f"Upgrade holoviews to {required} or newer."
        )


_check_holoviews_version(hv.__version__)

gv.extension("bokeh", inline=True)


class GVPlot(param.Parameterized):
    """Wraps GeoViews with a convenient, typed API for spatial data visualisation.

    Parameters
    ----------
    geodataframe : geopandas.GeoDataFrame, optional
        Primary input data as a GeoDataFrame. Geometry type determines which
        GeoViews element (Points, Path, Polygons) is produced.
    kdims : list, optional
        Key dimensions passed to the GeoViews element. Defaults to ``None``,
        which lets each GeoViews element use its own built-in default.
    vdims : list, optional
        Value dimensions passed to the GeoViews element. Defaults to ``None``,
        which causes GeoViews to treat all non-geometry columns as value
        dimensions. Hover tooltips and the popup show these columns only. An
        empty list means no tooltips and no popup, unless the caller asks for
        hover themselves: ``'hover'`` or a hover tool in a ``tools`` list, or
        ``hover_tooltips`` that name no column (such as ``$x``). A caller's
        own ``hover_tooltips`` are kept when every column they name with
        ``@`` is in ``vdims``; otherwise they are replaced, with a
        ``UserWarning``. A colour swatch (``$color[hex]:name``) is not
        checked.
    group : str
        Group label applied to the GeoViews element. Together with ``label``,
        forms HoloViews' two-level ``group.label`` naming hierarchy for element
        identification and ``opts`` targeting. Unlike ``label``, ``group`` is
        forwarded unchanged in all rendering methods, including categorical ones.
    label : str
        Instance label applied to the GeoViews element. In ``to_overlay()`` and
        non-categorical ``to_elements()`` calls this is forwarded directly —
        the standard HoloViews convention for naming elements and targeting opts.
        Has no effect in ``to_category_overlay()`` or categorical ``to_elements()``
        calls, where each element's label is derived from its category value
        (``str(category_value)``) to drive per-category legend grouping.
    tile_url : str
        Tile source URL for the basemap. Defaults to OpenStreetMap.
    point_opts : dict
        ``opts`` kwargs forwarded to ``gv.Points`` elements.
    line_opts : dict
        ``opts`` kwargs forwarded to ``gv.Path`` elements.
    polygon_opts : dict
        ``opts`` kwargs forwarded to ``gv.Polygons`` elements.
    overlay_opts : dict
        ``opts`` kwargs forwarded to ``hv.Overlay`` elements.
    hover : bool
        When ``False``, suppresses the hover tool and tooltips on all geometry
        elements. Individual geometry types can also opt out by including a
        ``tools`` list without ``'hover'`` in their respective opts parameter.
        Defaults to ``True``.
    popup : bool
        When ``True``, attaches a tap-activated popup to all geometry elements.
        The popup content and column/label behaviour mirrors the hover tooltip
        exactly. ``hover`` and ``popup`` are independent and can be active
        simultaneously. Individual geometry types can suppress the popup by
        including a ``tools`` list without ``'tap'`` in their respective opts
        parameter. Defaults to ``False``. Building a plot never changes
        ``popup`` or ``hover``.

        The popup content is delivered as a core ``bokeh.models.Div`` and
        renders with bokeh.js alone (no panel.js needed). For air-gapped
        (offline, no-CDN) use, load the page resources inline so bokeh.js
        itself reaches the browser::

            hv.extension('bokeh', inline=True)
            pn.config.inline = True  # if Panel is also imported in the session

    Notes
    -----
    What a build does with awkward data (see ``_prepared_frame``). None of
    it changes ``geodataframe`` itself, and the ``points``, ``lines``,
    ``polygons``, ``geoms``, ``categories`` and ``category_values``
    properties always describe ``geodataframe`` as it is:

    - a frame whose coordinate system is set and is not EPSG:4326 is
      converted to EPSG:4326 in a copy. A frame with no coordinate system
      is taken to be longitude/latitude, with a ``UserWarning`` when its
      coordinates fall outside -180..180 / -90..90;
    - rows that cannot be drawn are left out with one ``UserWarning`` that
      gives the counts: a missing or empty geometry, a geometry type other
      than point, line or polygon, and lines or polygons (or parts of
      multi-part ones) lying wholly outside the latitudes the map can show;
    - in category mode, rows whose category value is missing are drawn as
      one more element per geometry type, labelled ``(missing)``, after
      all the other elements, so that it is the last legend entry. This
      concerns the built-in category colours only: a colour expression of
      the caller's own is passed on as given, and its mapping and
      ``default`` decide how such rows look;
    - values HoloViews cannot draw are shown as text: durations
      (``0 days 00:01:30``) and intervals (``(0, 10]``, as ``pd.cut``
      makes), and lists, dicts, decimals and custom objects in ``object``
      columns. A ``pd.cut`` column can be the category;
    - a column in which every value is missing is never picked as the
      category by itself; it can still be named explicitly;
    - the geometry is always what is drawn. Columns called ``Longitude``
      or ``Latitude`` are ordinary attribute columns; for a frame that has
      one, the elements' key dimensions are named ``gvplot_lon`` and
      ``gvplot_lat`` so that HoloViews does not read the columns as
      positions (see ``_element_kdims``);
    - a column name that cannot be used (not a string, empty, duplicated,
      or equal to one of the caller's own ``kdims``) raises ``ValueError``
      when building.

    Data to which none of this applies is handed to the elements as it is,
    not as a copy.

    How lines are drawn (review finding R-23). With hover or the popup on,
    and in category mode, the drawn data of a line element has one row per
    line segment, so that a tooltip or popup belongs to the segment under
    the pointer. HoloViews prepares such data slowly, several milliseconds
    per line. A line element therefore carries no hover option of its own:
    HoloViews draws it one row per line, and a hook that ``GVPlot`` puts
    first among the element's ``hooks`` (``_cut_lines_hook``) cuts the
    drawn lines into segments and adds the hover tool. In category mode a
    line element carries its category's colour as a fixed ``color``. What
    is drawn is the same either way. The slower HoloViews route is still
    used when ``line_opts`` itself asks for per-segment data or for a
    hover tool only HoloViews can build (see ``_uses_fast_lines``).
    """

    geodataframe = param.ClassSelector(
        class_=gpd.GeoDataFrame,
        default=None,
        allow_None=True,
        doc="Primary input GeoDataFrame. Geometry type determines which element "
        "type (Points, Path, Polygons) is produced.",
    )

    kdims = param.List(
        default=None,
        allow_None=True,
        item_type=(str, tuple, hv.Dimension),
        doc="Key dimensions for GeoViews elements. Accepts str, a 2-element tuple "
        "('name', 'label'), or hv.Dimension; gv.Dimension is the same class (GeoViews "
        "re-exports it from HoloViews). Defaults to None, which lets each GeoViews "
        "element use its own built-in default.",
    )

    vdims = param.List(
        default=None,
        allow_None=True,
        item_type=(str, tuple, hv.Dimension),
        doc="Value dimensions for GeoViews elements. Accepts str, a 2-element tuple "
        "('name', 'label'), or hv.Dimension; gv.Dimension is the same class (GeoViews "
        "re-exports it from HoloViews). Defaults to None, which causes GeoViews to "
        "treat all non-geometry columns as value dimensions. An empty list means no "
        "hover tooltips and no popup.",
    )

    group = param.String(
        default="",
        doc="Group label applied to GeoViews elements. Together with label, forms "
        "HoloViews' two-level naming hierarchy (group.label) used for element "
        "identification and opts targeting. Forwarded unchanged in all rendering "
        "methods, including categorical mode where label is overridden.",
    )

    label = param.String(
        default="",
        doc="Instance label applied to GeoViews elements. Forwarded verbatim in "
        "to_overlay() and non-categorical to_elements() calls. Has no effect in "
        "to_category_overlay() or categorical to_elements() calls — each element's "
        "label is set to str(category_value) for per-category legend grouping.",
    )

    tile_url = param.String(
        default="https://c.tile.openstreetmap.org/{Z}/{X}/{Y}.png",
        doc="Tile source URL for the basemap. Defaults to OpenStreetMap tiles.",
    )

    point_opts = param.Dict(
        default={},
        doc="opts kwargs forwarded to gv.Points elements.",
    )

    line_opts = param.Dict(
        default={},
        doc="opts kwargs forwarded to gv.Path elements.",
    )

    polygon_opts = param.Dict(
        default={},
        doc="opts kwargs forwarded to gv.Polygons elements.",
    )

    overlay_opts = param.Dict(
        default={},
        doc="opts kwargs forwarded to hv.Overlay elements.",
    )

    hover = param.Boolean(
        default=True,
        doc=(
            "When ``False``, suppresses the hover tool and tooltips on all geometry "
            "elements. Individual geometry types can also opt out by including a "
            "``tools`` list without ``'hover'`` in their respective opts parameter. "
            "Defaults to ``True``."
        ),
    )

    popup = param.Boolean(
        default=False,
        doc=(
            "When ``True``, attaches a tap-activated popup to all geometry elements. "
            "The popup content and column/label behaviour mirrors the hover tooltip "
            "exactly. ``hover`` and ``popup`` are independent and can be active "
            "simultaneously. Individual geometry types can suppress the popup by "
            "including a ``tools`` list without ``'tap'`` in their respective opts "
            "parameter. Defaults to ``False``. Building a plot never changes "
            "``popup`` or ``hover``."
        ),
    )

    _DEFAULT_PALETTE: list[str] = [
        "#" + "".join(f"{int(c * 255):02x}" for c in rgb)
        for rgb in cc.glasbey_category10
    ]
    _GEOM_OPTS_DEFAULTS: dict = {"tools": ["hover"]}
    _OVERLAY_OPTS_DEFAULTS: dict = {"tools": ["wheel_zoom"]}
    _EXCLUDED_TOOLTIP_COLS: frozenset = frozenset(
        {"geometry", "Shape_Length", "Shape_Area"}
    )

    # HoloViews draws the popup's close button ("x") in the text colour it
    # inherits from the page, on a popup box that Bokeh always paints white.
    # On a dark-themed page that is light on white, so the "x" cannot be
    # seen (review finding R-09). This core-Bokeh stylesheet, placed on the
    # figure, gives the popup box a dark text colour of its own. It is added
    # by ``_popup_stylesheet_hook``.
    _POPUP_BOX_STYLESHEET: str = ".bk-Panel { color: #212529; }"

    _POINT_TYPES: frozenset = frozenset({"Point", "MultiPoint"})
    _LINE_TYPES: frozenset = frozenset({"LineString", "MultiLineString"})
    _POLYGON_TYPES: frozenset = frozenset({"Polygon", "MultiPolygon"})
    _MULTIPART_TYPES: frozenset = frozenset(
        {"MultiPoint", "MultiLineString", "MultiPolygon"}
    )

    # Label of the element that holds the rows whose category value is
    # missing (review finding R-06).
    _MISSING_LABEL: str = "(missing)"

    # What ``pandas.api.types.infer_dtype`` reports for an ``object`` column
    # whose values HoloViews can draw as they are, and the Python types of
    # such values (review finding R-17). Anything else in an ``object``
    # column (lists, dicts, sets, decimals, durations, custom objects) is
    # handed to the elements as text; see ``_text_for_undrawable_values``.
    _DRAWABLE_INFERRED: frozenset = frozenset(
        {
            "string",
            "bytes",
            "floating",
            "integer",
            "mixed-integer-float",
            "complex",
            "boolean",
            "datetime64",
            "datetime",
            "date",
            "time",
            "period",
            "empty",
        }
    )
    _DRAWABLE_VALUE_TYPES: tuple = (
        str,
        bytes,
        bool,
        int,
        float,
        complex,
        np.generic,
        datetime.date,
        datetime.time,
        pd.Period,
    )

    # The default map projection (Web Mercator) cannot show latitudes beyond
    # about 85.05 degrees and cuts lines at longitude 180. Only geometries
    # whose bounds reach these values are examined more closely (review
    # finding R-25); the values are a little inside the true limits on
    # purpose, so that nothing near them is missed.
    _MAP_LATITUDE_REACH: float = 85.0
    _MAP_LONGITUDE_REACH: float = 180.0

    # The GeoViews default key dimensions, and the names used in their
    # place when the frame has a column called ``Longitude`` or
    # ``Latitude`` (see ``_element_kdims``).
    _DEFAULT_KDIMS: tuple = ("Longitude", "Latitude")
    _INTERNAL_KDIMS: tuple = ("gvplot_lon", "gvplot_lat")

    # Lines are drawn by the fast route wherever it applies (review finding
    # R-23; see ``_uses_fast_lines`` and ``_cut_lines_hook``). Setting this
    # to ``False`` brings back the slow route everywhere: HoloViews then
    # makes the per-segment data itself. It is a private switch, kept so
    # that the tests can draw both routes and compare them.
    _FAST_LINES: bool = True

    # Line renderers that were visible when ``_add_line_hover`` gave them
    # their hover tool. A hover tool is taken over for new lines only if
    # all its lines are in here and are hidden now (lines of an earlier
    # frame of a ``DynamicMap``); lines the caller draws hidden are never
    # in here, so they keep their tool.
    _SHOWN_LINE_RENDERERS: weakref.WeakSet = weakref.WeakSet()

    _category: str | None = None

    def __init__(self, **params: Any) -> None:
        """Initialise parameters, dimension validation and the popup-streams list."""
        super().__init__(**params)
        self._popup_streams: list = []
        self._validate_kdims()
        self._validate_vdims()
        self.param.watch(
            self._on_validated_param_change, ["geodataframe", "kdims", "vdims"]
        )

    @staticmethod
    def _validate_dim_tuple(dim: tuple) -> None:
        """Raise ValueError if *dim* is not a valid 2-element string tuple.

        Valid form: ``('name', 'label')`` where both elements are ``str``.
        """
        if len(dim) != 2 or not all(isinstance(el, str) for el in dim):
            raise ValueError(
                f"Dimension tuples must be ('name', 'label') with both elements as "
                f"strings. Got: {dim!r}."
            )

    def _validate_vdims(self) -> None:
        """Raise ValueError if any vdim is malformed or not a geodataframe column."""
        if not self.vdims:
            return
        for d in self.vdims:
            if isinstance(d, tuple):
                self._validate_dim_tuple(d)
        if self.geodataframe is None:
            return
        gdf_cols = set(self.geodataframe.columns)

        def _name(d) -> str:
            if isinstance(d, str):
                return d
            if isinstance(d, tuple):
                return d[0]
            return d.name

        missing = [_name(d) for d in self.vdims if _name(d) not in gdf_cols]
        if missing:
            raise ValueError(
                f"vdims {missing!r} do not exist as columns in geodataframe. "
                f"For tuple vdims the first element must be the column name. "
                f"Available columns: {sorted(gdf_cols)}."
            )

    def _validate_kdims(self) -> None:
        """Raise ValueError if any kdim tuple is malformed."""
        if not self.kdims:
            return
        for d in self.kdims:
            if isinstance(d, tuple):
                self._validate_dim_tuple(d)

    def _on_validated_param_change(self, *events: Any) -> None:
        """Validate ``geodataframe``, ``kdims`` and ``vdims`` after an update.

        A ``kdims`` change validates ``kdims``; a ``geodataframe`` or
        ``vdims`` change validates ``vdims`` against the frame. If validation
        fails, each of these three parameters that the update changed is put
        back to its previous value before the error is raised, so a rejected
        assignment leaves them as they were. Other parameters set in the same
        ``self.param.update`` call are not restored. The pinned category is
        cleared only when a new ``geodataframe`` is accepted.

        Parameters
        ----------
        *events:
            The ``param`` events for the changed parameters (several when
            they are set together with ``self.param.update``).
        """
        changed = {event.name for event in events}
        try:
            if "kdims" in changed:
                self._validate_kdims()
            if changed & {"geodataframe", "vdims"}:
                self._validate_vdims()
        except Exception:
            with param.parameterized.discard_events(self):
                for event in events:
                    setattr(self, event.name, event.old)
            raise
        if any(event.name == "geodataframe" for event in events):
            self._category = None

    @staticmethod
    def _is_string_series(series: pd.Series) -> bool:
        """Return True if *series* holds string data.

        Covers both ``pd.StringDtype`` columns and ``object`` dtype columns
        whose non-null values are inferred as strings by pandas.
        """
        if isinstance(series.dtype, pd.StringDtype):
            return True
        if series.dtype == object:
            inferred = pd.api.types.infer_dtype(series.dropna(), skipna=True)
            return inferred in ("string", "unicode", "empty")
        return False

    def _string_columns(self, gdf: gpd.GeoDataFrame) -> list[str]:
        """Column names in *gdf* that hold string data.

        Returns columns whose dtype is ``pd.StringDtype`` or ``object`` with
        all non-null values inferred as strings.  Non-string ``object`` columns
        (e.g. columns containing lists or dicts) are excluded silently.
        """
        candidates = gdf.select_dtypes(include=["object", "string"]).columns
        return [col for col in candidates if self._is_string_series(gdf[col])]

    def _candidate_category_columns(self) -> Iterator[str]:
        """Yield the columns that can be picked as the category, best first.

        The one rule behind ``category``, ``categories`` and
        ``is_categorical``: first the ``dtype='category'`` columns, then the
        string columns with at most 20 unique values. A column in which every
        value is missing is skipped, because there is nothing to tell rows
        apart by; in a frame with no rows at all nothing is skipped.
        """
        gdf = self.geodataframe
        if gdf is None:
            return
        no_rows = len(gdf) == 0
        for col, series in gdf.select_dtypes(include="category").items():
            if no_rows or series.notna().any():
                yield col
        for col in self._string_columns(gdf):
            count = gdf[col].nunique()
            if count <= 20 and (no_rows or count > 0):
                yield col

    @property
    def category(self) -> str | None:
        """Name of the active category column in geodataframe.

        Returns the pinned column if one has been set via the setter.
        Otherwise returns the first ``dtype='category'`` column, falling back
        to the first string column (``dtype='object'`` or ``pd.StringDtype``)
        with at most 20 unique values. A column in which every value is
        missing is skipped; it can still be pinned or named explicitly.
        Returns ``None`` if geodataframe is ``None`` or no qualifying column exists.
        """
        if self.geodataframe is None:
            return None
        if self._category is not None:
            return self._category
        return next(self._candidate_category_columns(), None)

    @category.setter
    def category(self, value: str) -> None:
        """Pin the active category column.

        Parameters
        ----------
        value:
            Name of the column to set as active. Must exist in geodataframe and be
            either ``dtype='category'``, or a string column
            (``dtype='object'`` or ``pd.StringDtype``) with at most 20 unique
            values.

        Raises
        ------
        TypeError
            If the column has ``dtype='object'`` but contains non-string values
            (e.g. lists or dicts).
        ValueError
            If geodataframe is ``None``, the column does not exist, or the column
            does not meet the category criteria.
        """
        if self.geodataframe is None:
            raise ValueError("Cannot set category: geodataframe is None.")
        if value not in self.geodataframe.columns:
            raise ValueError(f"Column {value!r} does not exist in geodataframe.")
        col = self.geodataframe[value]
        if col.dtype.name == "category":
            self._category = value
            return
        if self._is_string_series(col) and col.nunique() <= 20:
            self._category = value
            return
        if col.dtype == object and not self._is_string_series(col):
            raise TypeError(
                f"Column {value!r} has dtype 'object' but contains non-string values "
                f"(e.g. lists or dicts). Only string or categorical data is supported."
            )
        raise ValueError(
            f"Column {value!r} is not dtype 'category' and is not a low-cardinality "
            f"string column (found {col.nunique()} unique values, max 20)."
        )

    @property
    def points(self) -> gpd.GeoDataFrame:
        """Single-part Point geometries from geodataframe, columns preserved.

        Returns an empty GeoDataFrame if geodataframe is None or contains no
        Point/MultiPoint rows.
        """
        if self.geodataframe is None:
            return gpd.GeoDataFrame()
        return self._subset_of(self.geodataframe, self._POINT_TYPES)

    @property
    def lines(self) -> gpd.GeoDataFrame:
        """Single-part LineString geometries from geodataframe, columns preserved.

        Returns an empty GeoDataFrame if geodataframe is None or contains no
        LineString/MultiLineString rows.
        """
        if self.geodataframe is None:
            return gpd.GeoDataFrame()
        return self._subset_of(self.geodataframe, self._LINE_TYPES)

    @property
    def polygons(self) -> gpd.GeoDataFrame:
        """Single-part Polygon geometries from geodataframe, columns preserved.

        Returns an empty GeoDataFrame if geodataframe is None or contains no
        Polygon/MultiPolygon rows.
        """
        if self.geodataframe is None:
            return gpd.GeoDataFrame()
        return self._subset_of(self.geodataframe, self._POLYGON_TYPES)

    @staticmethod
    def _subset_of(
        frame: gpd.GeoDataFrame,
        geom_types: frozenset,
        geom_type: pd.Series | None = None,
    ) -> gpd.GeoDataFrame:
        """Return the rows of *frame* of one geometry family, as single parts.

        The one filter behind the ``points``, ``lines`` and ``polygons``
        properties and ``_geometry_subsets``: rows whose geometry type is in
        *geom_types* are kept, multipart geometries are split into their
        parts, and the index is renumbered from zero. When no kept row is
        multipart, ``explode`` is skipped; the geometry column is then moved
        to the end here, where ``explode`` would have put it.

        Parameters
        ----------
        frame : geopandas.GeoDataFrame
            The frame to filter.
        geom_types : frozenset
            Geometry type names to keep, for example ``_POINT_TYPES``.
        geom_type : pandas.Series, optional
            ``frame.geom_type``, when the caller already has it.

        Returns
        -------
        geopandas.GeoDataFrame
            The matching rows, columns and coordinate system preserved.
        """
        if geom_type is None:
            geom_type = frame.geom_type
        kept = geom_type.isin(geom_types)
        rows = frame.loc[kept]
        if geom_type[kept].isin(GVPlot._MULTIPART_TYPES).any():
            rows = rows.explode(index_parts=False)
        else:
            is_geometry = rows.columns == rows.geometry.name
            rows = rows.iloc[
                :, [*np.flatnonzero(~is_geometry), *np.flatnonzero(is_geometry)]
            ]
        return rows.reset_index(drop=True)

    def _geometry_subsets(
        self, frame: gpd.GeoDataFrame | None = None
    ) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame]:
        """Return ``(points, lines, polygons)``, each computed once.

        The public ``points``, ``lines`` and ``polygons`` properties filter
        and split the whole frame on every access. A build reads each of
        them once, here, and hands the result to the routines that need it
        (review finding R-03). Nothing is cached between builds, so an edit
        made to ``geodataframe`` in place is seen by the next build.

        Parameters
        ----------
        frame : geopandas.GeoDataFrame, optional
            The frame to split. A build passes the frame from
            ``_prepared_frame``. ``None`` (default) splits ``geodataframe``
            as it is, which gives the values of the ``points``, ``lines``
            and ``polygons`` properties.

        Returns
        -------
        tuple of geopandas.GeoDataFrame
            The point, line and polygon rows of the frame, in that order.
        """
        if frame is None:
            frame = self.geodataframe
        if frame is None:
            return gpd.GeoDataFrame(), gpd.GeoDataFrame(), gpd.GeoDataFrame()
        geom_type = frame.geom_type
        return (
            self._subset_of(frame, self._POINT_TYPES, geom_type),
            self._subset_of(frame, self._LINE_TYPES, geom_type),
            self._subset_of(frame, self._POLYGON_TYPES, geom_type),
        )

    def _own_key_dimension_names(self) -> list[str]:
        """Return the names in the caller's ``kdims``; empty when unset."""
        return [
            d if isinstance(d, str) else d[0] if isinstance(d, tuple) else d.name
            for d in self.kdims or []
        ]

    def _element_kdims(self) -> list | None:
        """Return the key dimensions to build the elements with.

        The geometry is always what is drawn. HoloViews, however, reads a
        column whose name equals a key dimension of the element as the
        positions to draw, in place of the geometry, and the GeoViews
        default key dimensions are called ``Longitude`` and ``Latitude``.
        So when the caller has not set ``kdims`` and ``geodataframe`` has a
        column with one of those two names, the elements are given the
        internal names in ``_INTERNAL_KDIMS`` instead (with an underscore
        appended until neither is a column name). The columns are then
        ordinary attribute columns: shown in hover and popup, usable for
        colour, and never used as positions.

        In every other case the caller's ``kdims`` is returned as it is
        (``None`` lets each element use the GeoViews defaults), so frames
        without such columns are built exactly as before.

        Returns
        -------
        list or None
            The ``kdims`` argument for the element constructors.
        """
        if self.kdims or self.geodataframe is None:
            return self.kdims
        columns = set(self.geodataframe.columns)
        if not columns & set(self._DEFAULT_KDIMS):
            return self.kdims
        names = list(self._INTERNAL_KDIMS)
        while any(name in columns for name in names):
            names = [name + "_" for name in names]
        return names

    def _check_column_names(self, gdf: gpd.GeoDataFrame) -> None:
        """Raise a clear ``ValueError`` for column names that cannot be drawn.

        HoloViews turns every column it is given into a dimension, and some
        column names make that fail with an error that does not name the
        column (review finding R-27). The cases checked are exactly those
        found to fail on both supported stacks:

        - a name that is not a string (a number, ``None``, a tuple, bytes);
        - an empty name;
        - a name used by more than one column;
        - a name equal to one of the caller's own ``kdims``.

        HoloViews reads a column named like a key dimension as the
        positions to draw, in place of the geometry. Columns called
        ``Longitude`` or ``Latitude`` (the default key dimensions) are not
        an error: ``_element_kdims`` gives the elements other key-dimension
        names, so those columns are ordinary attribute columns and the
        geometry is drawn. Only a clash with names the caller chose
        themselves is refused.

        When ``vdims`` is set, only the columns it names are handed to
        HoloViews, so the first three checks apply to those columns only;
        the last applies to every column in both cases. The active geometry
        column is not checked. Every other name (spaces, punctuation,
        non-English letters, ``x``, ``index``) works and is accepted.

        Parameters
        ----------
        gdf : geopandas.GeoDataFrame
            The caller's frame.

        Raises
        ------
        ValueError
            Naming the column and saying to rename it.
        """
        geometry_name = gdf.active_geometry_name
        names = [c for c in gdf.columns if geometry_name is None or c != geometry_name]
        vdim_names = self._element_vdims()
        checked = names
        if vdim_names:
            wanted = set(vdim_names)
            checked = [c for c in names if isinstance(c, str) and c in wanted]
        advice = "Rename the column before plotting, for example with "
        seen = set()
        for name in checked:
            if not isinstance(name, str):
                raise ValueError(
                    f"Column name {name!r} is not text (it is of type "
                    f"{type(name).__name__}). GVPlot needs every column name to "
                    f"be a non-empty string. {advice}"
                    f"gdf.rename(columns={{{name!r}: {str(name)!r}}})."
                )
            if name == "":
                raise ValueError(
                    "A column has an empty name (''). GVPlot needs every column "
                    f"name to be a non-empty string. {advice}"
                    "gdf.rename(columns={'': 'value'})."
                )
            if name in seen:
                raise ValueError(
                    f"Column name {name!r} is used by more than one column. "
                    "GVPlot needs every column name to be different. Rename or "
                    "drop the extra columns before plotting."
                )
            seen.add(name)
        key_names = self._own_key_dimension_names()
        for name in names:
            if isinstance(name, str) and name in key_names:
                raise ValueError(
                    f"Column name {name!r} cannot be used with kdims={key_names!r}: "
                    "a column named like a key dimension is read as the positions "
                    "to draw, in place of the geometry. Give kdims other names, "
                    "or rename the column before plotting, for example with "
                    f"gdf.rename(columns={{{name!r}: {name + '_value'!r}}})."
                )

    @classmethod
    def _is_undrawable_value(cls, value: Any) -> bool:
        """Say whether a value of an ``object`` column must be shown as text.

        Missing values and the kinds HoloViews draws as they are (text,
        bytes, numbers, booleans, dates, times, periods) give ``False``.
        Everything else gives ``True``: containers (list, tuple, dict, set,
        NumPy array), ``decimal.Decimal``, durations, geometries and any
        other object.
        """
        if value is None or value is pd.NA or value is pd.NaT:
            return False
        if isinstance(value, np.timedelta64):
            return True
        return not isinstance(value, cls._DRAWABLE_VALUE_TYPES)

    @staticmethod
    def _is_duration_or_interval(
        dtype: np.dtype | pd.api.extensions.ExtensionDtype,
    ) -> bool:
        """Say whether a column (or category) type holds durations or intervals."""
        return isinstance(dtype, pd.IntervalDtype) or (
            getattr(dtype, "kind", None) == "m"
        )

    def _text_for_undrawable_values(
        self, frame: gpd.GeoDataFrame, geometry_name: str
    ) -> dict[str, pd.Series]:
        """Return replacement columns in which undrawable values are text.

        Looks at the ``object``, duration and interval columns the elements
        will be given (the ``vdims`` columns when ``vdims`` is set, otherwise
        every column but the geometry). A column holding values HoloViews
        cannot draw, which would stop the drawing with an unclear error
        (review findings R-17 and R-35), is returned with each such value
        replaced by ``str(value)``; its other values, missing ones included,
        are kept, except that a missing ``NaT`` becomes ``nan``. The popup
        already shows ``str(value)``, so its text does not change.

        A ``category`` column whose categories are durations or intervals
        (from ``pd.cut``, say) keeps its type and order; its categories are
        renamed to their text. A column with no values at all is left alone,
        because it draws as it is; only one of interval type does not, and
        becomes an ``object`` column of missing values.

        A ``string`` column whose missing values are ``pd.NA`` becomes an
        ``object`` column with ``nan`` in their place (R-50).

        Parameters
        ----------
        frame : geopandas.GeoDataFrame
            The frame being prepared for a build. It is not modified.
        geometry_name : str
            Name of the active geometry column.

        Returns
        -------
        dict[str, pandas.Series]
            ``{column name: replacement column}``; empty when nothing needs
            converting, which is the usual case.
        """
        columns = self._element_vdims() or [
            c for c in frame.columns if c != geometry_name
        ]
        converted: dict[str, pd.Series] = {}
        for col in columns:
            series = frame[col]
            if not isinstance(series, pd.Series):
                continue
            if isinstance(series.dtype, pd.CategoricalDtype):
                names = series.cat.categories
                if self._is_duration_or_interval(names.dtype) and series.notna().any():
                    converted[col] = series.cat.rename_categories(
                        [str(name) for name in names]
                    )
                continue
            if (
                isinstance(series.dtype, pd.StringDtype)
                and series.dtype.na_value is pd.NA
            ):
                # HoloViews 1.21 cannot make a hover tooltip from ``pd.NA``.
                if series.isna().any():
                    text = series.astype(object)
                    converted[col] = text.where(series.notna(), np.nan)
                continue
            if series.dtype == object:
                inferred = pd.api.types.infer_dtype(series, skipna=True)
                if inferred in self._DRAWABLE_INFERRED:
                    continue
            elif not self._is_duration_or_interval(series.dtype):
                continue
            values = series.to_numpy(dtype=object, copy=True)
            changed = isinstance(series.dtype, pd.IntervalDtype)
            for position, value in enumerate(values):
                if self._is_undrawable_value(value):
                    values[position] = str(value)
                    changed = True
            if changed:
                # ``NaT`` as the first drawn value would make HoloViews give
                # the text a date format in the tooltip.
                values = [np.nan if value is pd.NaT else value for value in values]
                converted[col] = pd.Series(values, index=series.index, dtype=object)
        return converted

    def _uses_default_projection(self) -> bool:
        """Say whether the plot is drawn in the default map projection.

        ``False`` when the caller set a ``projection`` option in
        ``line_opts``, ``polygon_opts`` or ``overlay_opts``.
        """
        return not any(
            "projection" in user_opts
            for user_opts in (self.line_opts, self.polygon_opts, self.overlay_opts)
        )

    def _off_map_rows(
        self, frame: gpd.GeoDataFrame
    ) -> tuple[np.ndarray, dict[int, Any], int] | None:
        """Find the lines and polygons the default map cannot show at all.

        The default projection (Web Mercator) stops at about 85.05 degrees
        north and south. A line lying wholly beyond that makes the drawing
        fail, and a polygon there is silently not drawn while the popup
        still counts its row (review finding R-25). The same holds for one
        part of a multi-part line or polygon, because each part becomes a
        row of its own when the frame is split by geometry type.

        Every part whose bounds lie wholly beyond ``_MAP_LATITUDE_REACH`` is
        projected the way GeoViews projects it. A row all of whose parts
        come back empty is marked to be left out; a multi-part row with
        only some such parts keeps its other parts. Points are never
        touched: they draw without harm.

        Parameters
        ----------
        frame : geopandas.GeoDataFrame
            The frame being prepared, in longitude/latitude.

        Returns
        -------
        tuple or None
            ``(rows, reduced, parts)``: one boolean per row of *frame*,
            ``True`` for a row to leave out; ``{row position: geometry}``
            for the multi-part rows that lose some of their parts, with
            the geometry made of the parts that stay; and the number of
            parts those rows lose. ``None`` when nothing can be affected,
            which is the usual case, or when the caller set their own
            ``projection`` (whose limits are not known here).
        """
        if frame.empty or not self._uses_default_projection():
            return None
        reach = self._MAP_LATITUDE_REACH
        _, min_y, _, max_y = frame.total_bounds
        if not (max_y > reach or min_y < -reach):
            return None
        geometry = frame.geometry
        bounds = geometry.bounds
        candidates = (
            ((bounds["maxy"] > reach) | (bounds["miny"] < -reach))
            & geometry.geom_type.isin(self._LINE_TYPES | self._POLYGON_TYPES)
        ).to_numpy()
        source = ccrs.PlateCarree()

        def _is_off_map(part: Any) -> bool:
            _, part_min_y, _, part_max_y = part.bounds
            if not (part_min_y > reach or part_max_y < -reach):
                return False
            try:
                return ccrs.GOOGLE_MERCATOR.project_geometry(part, source).is_empty
            except Exception:  # noqa: BLE001 - left for the drawing to report
                return False

        off_map = np.zeros(len(frame), dtype=bool)
        reduced: dict[int, Any] = {}
        parts_left_out = 0
        for position in np.flatnonzero(candidates):
            geom = geometry.iloc[position]
            parts = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
            kept = [part for part in parts if not _is_off_map(part)]
            if not kept:
                off_map[position] = True
            elif len(kept) < len(parts):
                reduced[int(position)] = type(geom)(kept)
                parts_left_out += len(parts) - len(kept)
        return off_map, reduced, parts_left_out

    def _prepared_frame(self) -> gpd.GeoDataFrame | None:
        """Return the frame a build hands to the elements.

        Run once per build. In this order it:

        1. checks the column names (``_check_column_names``, R-27);
        2. leaves out rows that cannot be drawn: a missing geometry, an
           empty geometry, or a geometry type other than point, line or
           polygon (for example a GeometryCollection) (R-24);
        3. converts a frame whose coordinate system is set and is not
           EPSG:4326 to EPSG:4326 (R-11). Axis order is ignored, so
           GeoJSON's CRS84 is not converted. A frame with no coordinate
           system is still taken to be longitude/latitude, with a
           ``UserWarning`` when its coordinates fall outside
           -180..180 / -90..90;
        4. leaves out lines and polygons, and parts of multi-part lines
           and polygons, that lie wholly outside the latitudes the map can
           show (``_off_map_rows``, R-25);
        5. turns values HoloViews cannot draw into text: durations,
           intervals, and awkward values in ``object`` columns
           (``_text_for_undrawable_values``, R-17 and R-35). Missing
           values of a ``string`` column become ``nan`` (R-50).

        The rows and parts left out in 2 and 4 are reported in one
        ``UserWarning`` that gives the count for each reason.

        When none of this applies, which is the case for data that worked
        before these checks existed, the caller's own frame is returned,
        not a copy. Otherwise the result is a new frame; ``geodataframe``
        and the ``points``, ``lines`` and ``polygons`` properties are never
        changed and keep describing the caller's data in its own
        coordinates.

        Returns
        -------
        geopandas.GeoDataFrame or None
            The frame to split into elements; ``None`` when
            ``geodataframe`` is ``None``.

        Raises
        ------
        ValueError
            From ``_check_column_names``.
        """
        gdf = self.geodataframe
        if gdf is None:
            return None
        self._check_column_names(gdf)
        geometry_name = gdf.active_geometry_name
        if geometry_name is None:
            return gdf
        frame = gdf
        geometry = gdf.geometry
        left_out: list[tuple[int, str]] = []

        undrawn = ~geometry.geom_type.isin(
            self._POINT_TYPES | self._LINE_TYPES | self._POLYGON_TYPES
        )
        empty = geometry.is_empty
        if undrawn.any() or empty.any():
            missing = geometry.isna()
            empty = empty & ~missing
            unsupported = undrawn & ~missing & ~empty
            left_out += [
                (int(missing.sum()), "a missing geometry"),
                (int(empty.sum()), "an empty geometry"),
                (
                    int(unsupported.sum()),
                    "a geometry type that is not a point, line or polygon",
                ),
            ]
            frame = gdf.loc[~(missing | empty | unsupported)]

        crs = frame.crs
        if crs is None:
            min_x, min_y, max_x, max_y = frame.total_bounds
            if min_x < -180 or max_x > 180 or min_y < -90 or max_y > 90:
                warnings.warn(
                    "geodataframe has no coordinate system (crs) and its "
                    "coordinates fall outside longitude -180..180 / latitude "
                    "-90..90. GVPlot draws them as longitude/latitude, so the "
                    "features will be in the wrong place. Set the frame's "
                    "coordinate system first, for example "
                    "gdf.set_crs('EPSG:3857'), and GVPlot will convert it.",
                    UserWarning,
                    stacklevel=4,
                )
        elif not crs.equals("EPSG:4326", ignore_axis_order=True):
            frame = frame.to_crs("EPSG:4326")

        parts_left_out = 0
        found = self._off_map_rows(frame)
        if found is not None:
            off_map, reduced, parts_left_out = found
            if reduced:
                trimmed = frame.geometry.copy()
                for position, geom in reduced.items():
                    trimmed.iloc[position] = geom
                frame = frame.assign(**{geometry_name: trimmed})
            if off_map.any():
                left_out.append(
                    (
                        int(off_map.sum()),
                        "a line or polygon lying wholly outside the latitudes "
                        "the map can show (about 85 degrees north and south)",
                    )
                )
                frame = frame.loc[~off_map]

        sentences = []
        reasons = [f"{count} with {reason}" for count, reason in left_out if count]
        if reasons:
            sentences.append(
                f"GVPlot left out {sum(count for count, _ in left_out)} of "
                f"{len(gdf)} rows that cannot be drawn: {'; '.join(reasons)}."
            )
        if parts_left_out:
            sentences.append(
                f"GVPlot left out {parts_left_out} "
                f"{'part' if parts_left_out == 1 else 'parts'} of multi-part "
                "lines or polygons lying wholly outside the latitudes the map "
                "can show (about 85 degrees north and south); the other parts "
                "of those features are drawn."
            )
        if sentences:
            warnings.warn(" ".join(sentences), UserWarning, stacklevel=4)

        converted = self._text_for_undrawable_values(frame, geometry_name)
        if converted:
            frame = frame.assign(**converted)
        return frame

    @property
    def geoms(self) -> list:
        """Shapely geometry objects from geodataframe as a plain list.

        Returns an empty list if geodataframe is None.
        """
        if self.geodataframe is None:
            return []
        return list(self.geodataframe.geometry)

    @property
    def is_multi_geom(self) -> bool:
        """True if geodataframe contains more than one distinct geometry family.

        Multi* variants are grouped with their single-part counterpart
        (e.g. MultiPoint → Point). Missing geometries are ignored. Returns
        False if geodataframe is None or contains only one geometry family.
        """
        if self.geodataframe is None:
            return False
        geom_type = self.geodataframe.geom_type.dropna()
        families = geom_type.str.replace("Multi", "", regex=False).unique()
        return len(families) > 1

    @property
    def is_categorical(self) -> bool:
        """True if geodataframe contains at least one qualifying category column.

        A column qualifies if it has dtype 'category', or is a string column
        (``dtype='object'`` or ``pd.StringDtype``) with at most 20 unique
        values. Non-string ``object`` columns, and columns in which every
        value is missing, are ignored.
        Returns False if geodataframe is None or no qualifying columns exist.
        """
        return next(self._candidate_category_columns(), None) is not None

    @property
    def categories(self) -> list:
        """Column names in geodataframe that qualify as category columns.

        A column qualifies if it has dtype 'category', or is a string column
        (``dtype='object'`` or ``pd.StringDtype``) with at most 20 unique
        values. Non-string ``object`` columns, and columns in which every
        value is missing, are ignored. dtype 'category'
        columns are listed first, followed by qualifying string columns.
        Returns an empty list if geodataframe is None or no qualifying columns exist.
        """
        return list(self._candidate_category_columns())

    @property
    def category_values(self) -> list:
        """Unique values of the active category column.

        Delegates to ``self.category`` to determine the active column, then
        returns its unique non-null values as a plain list. If the column has
        dtype ``category`` with ``ordered=True``, values are returned in the
        defined category order. Returns an empty list if ``geodataframe`` is ``None``
        or no qualifying category column exists.
        """
        col = self.category
        if col is None:
            return []
        series = self.geodataframe[col].dropna()
        if hasattr(series, "cat") and series.cat.ordered:
            present = set(series.unique())
            return [v for v in series.cat.categories if v in present]
        return series.unique().tolist()

    @classmethod
    def _tooltip_reference(cls, column: str) -> str:
        """Return the hover tooltip reference for a data column.

        Normally ``"@{column}"``. For a column called ``Longitude`` or
        ``Latitude`` a space is added after it. GeoViews 1.14 rewrites a
        tooltip that is exactly ``"@{Longitude}"`` or ``"@{Latitude}"``
        into the position of the pointer, because the tile layer's key
        dimensions have those names; with the space the tooltip is left
        alone and shows the column's value, as it does for every other
        column. The space cannot be seen in the tooltip.
        """
        reference = f"@{{{column}}}"
        return reference + " " if column in cls._DEFAULT_KDIMS else reference

    def _build_default_tooltips(self) -> list[tuple[str, str]]:
        """Generate default hover tooltip tuples for GeoViews elements.

        When ``vdims`` are declared, tooltips are built from those dimension names
        only; ``vdims=[]`` gives none. Otherwise all ``geodataframe`` columns are
        used, excluding geometry dtype columns and ArcGIS-specific columns
        (``Shape_Length``, ``Shape_Area``).

        Returns
        -------
        list[tuple[str, str]]
            A list of ``(label, "@{column}")`` tuples suitable for passing to
            ``opts(..., tooltips=...)``. Returns an empty list for
            ``vdims=[]``, and when neither ``vdims`` nor ``geodataframe`` are
            available.
        """
        if self.vdims is not None:
            return [
                (v, self._tooltip_reference(v))
                if isinstance(v, str)
                else (v[1], self._tooltip_reference(v[0]))
                if isinstance(v, tuple)
                else (v.label, self._tooltip_reference(v.name))
                for v in self.vdims
            ]
        if self.geodataframe is not None:
            cols = [
                c
                for c in self.geodataframe.columns
                if c not in self._EXCLUDED_TOOLTIP_COLS
                and self.geodataframe[c].dtype.name != "geometry"
            ]
            return [(c, self._tooltip_reference(c)) for c in cols]
        return []

    def _resolve_category(self, category: str | bool) -> tuple[str, list]:
        """Validate a category argument and resolve it to ``(column_name, values)``.

        Parameters
        ----------
        category:
            ``True`` resolves to the active category column (``self.category``).
            A string names an explicit column, which must qualify as a category
            column (dtype ``'category'`` or low-cardinality object with at most
            20 unique values).

        Returns
        -------
        tuple[str, list]
            ``(column_name, values_list)`` where values preserve category order
            for ordered categoricals.

        Raises
        ------
        TypeError
            If the named column has ``dtype='object'`` but contains non-string
            values (e.g. lists or dicts).
        ValueError
            If ``geodataframe`` is ``None``, no qualifying category column exists (for
            ``True``), or the named column does not qualify (for string input).
        """
        if self.geodataframe is None:
            raise ValueError("Cannot resolve category: geodataframe is None.")
        if not isinstance(category, str):
            col = self.category
            if col is None:
                raise ValueError(
                    "No qualifying category column found in geodataframe. "
                    "Columns must have dtype 'category' or be a string column "
                    "(object or StringDtype) with at most 20 unique values."
                )
            return col, self.category_values
        if category not in self.geodataframe.columns:
            raise ValueError(f"Column {category!r} does not exist in geodataframe.")
        col_data = self.geodataframe[category]
        if col_data.dtype.name == "category":
            series = col_data.dropna()
            if series.cat.ordered:
                present = set(series.unique())
                values = [v for v in series.cat.categories if v in present]
            else:
                values = series.unique().tolist()
            return category, values
        if self._is_string_series(col_data) and col_data.nunique() <= 20:
            return category, col_data.dropna().unique().tolist()
        if col_data.dtype == object and not self._is_string_series(col_data):
            raise TypeError(
                f"Column {category!r} has dtype 'object' but contains non-string "
                f"values (e.g. lists or dicts). Only string or categorical data is "
                f"supported."
            )
        raise ValueError(
            f"Column {category!r} does not qualify as a category column. "
            f"Columns must have dtype 'category' or be a string column "
            f"(object or StringDtype) with at most 20 unique values "
            f"(found {col_data.nunique()})."
        )

    def _build_global_category_palette(
        self, col: str, subsets: tuple | None = None
    ) -> dict[str, str]:
        """Build a single value→colour mapping shared across all geometry types.

        Iterates point, line, then polygon subsets in that order. Each unique
        category value is assigned the next available palette index on first
        encounter; subsequent appearances of the same value reuse the same
        colour. Only values actually present in a subset are counted — absent
        values do not reserve a slot.

        Parameters
        ----------
        col:
            Category column name in the GeoDataFrame.
        subsets:
            The ``(points, lines, polygons)`` frames from
            ``_geometry_subsets``, when the caller already has them.
            ``None`` (default) computes them here.

        Returns
        -------
        dict[str, str]
            Mapping of ``str(category_value)`` → hex colour string.
        """
        seen: dict[str, str] = {}
        palette = self._DEFAULT_PALETTE
        idx = 0
        if subsets is None:
            subsets = self._geometry_subsets()
        for subset in subsets:
            if subset.empty or col not in subset.columns:
                continue
            series = subset[col].dropna()
            if hasattr(series, "cat") and series.cat.ordered:
                observed = set(series.unique())
                values = [v for v in series.cat.categories if v in observed]
            else:
                values = series.unique()
            for c in values:
                key = str(c)
                if key not in seen:
                    seen[key] = palette[idx % len(palette)]
                    idx += 1
        return seen

    def _category_colours(self, col: str, subsets: tuple) -> tuple[dict, str]:
        """Return the category colours and the colour for missing values.

        Parameters
        ----------
        col:
            Category column name.
        subsets:
            The ``(points, lines, polygons)`` frames from
            ``_geometry_subsets``.

        Returns
        -------
        tuple[dict, str]
            ``(mapping, default)``: the value-to-colour mapping of
            ``_build_global_category_palette`` and the colour of the rows
            whose category value is missing (the ``_MISSING_LABEL``
            elements), which is the next palette colour after the real
            values. With no such rows the default is never used and stays
            the first palette colour, as it always was.
        """
        mapping = self._build_global_category_palette(col, subsets)
        palette = self._DEFAULT_PALETTE
        default_color = palette[0]
        if any(
            col in subset.columns and subset[col].isna().any() for subset in subsets
        ):
            default_color = palette[len(mapping) % len(palette)]
        return mapping, default_color

    @staticmethod
    def _lines_take_category_colour(line_opts: dict) -> bool:
        """Say whether lines get the category colour (no colour of the caller's)."""
        return "color" not in line_opts and "line_color" not in line_opts

    @staticmethod
    def _category_colour_of(element, col: str, mapping: dict, default: str) -> str:
        """Return the colour of a category element, from the value its rows hold.

        The value is looked up as it is, not as text, because that is what
        the colour expression of the slow route does: *mapping* is keyed by
        text, so a value that is not text (a ``category`` column of
        integers, say) is not found and gets *default*, as it always has
        (*default* is the first palette colour, or the colour of the
        ``(missing)`` rows when there are any).
        """
        value = element.data[col].iloc[0]
        try:
            if pd.isna(value):
                return default
            return mapping.get(value, default)
        except (TypeError, ValueError):
            return default

    def _build_overlay_elements(
        self,
        category: str | None = None,
        categories: list | None = None,
        subsets: tuple | None = None,
    ) -> list:
        """Build the raw list of GeoViews elements with the WMTS tile layer prepended.

        Creates ``gv.Points``, ``gv.Path``, and ``gv.Polygons`` from the
        corresponding geometry subsets. Empty elements are filtered out. No
        styling is applied here.

        Parameters
        ----------
        category:
            When falsy (``None``, ``False``, or ``""``; default ``None``), one
            element per geometry type is built from the full dataset. When a
            non-empty column name string is given, one element per unique
            category value is built per geometry type, each with
            ``label=str(value)`` for legend grouping. After all of those
            comes one element per geometry type labelled ``(missing)``, for
            the rows whose value is missing.
        categories:
            The category values, when the caller has already resolved them.
            ``None`` (default) resolves them here from *category*.
        subsets:
            The ``(points, lines, polygons)`` frames from
            ``_geometry_subsets``, when the caller already has them.
            ``None`` (default) computes them here.

        Returns
        -------
        list
            WMTS tile element followed by any non-empty geometry elements.
        """
        if self.geodataframe is None:
            return [gv.WMTS(self.tile_url)]
        element_vdims = self._element_vdims()
        element_kdims = self._element_kdims()
        if subsets is None:
            subsets = self._geometry_subsets()
        typed_subsets = tuple(zip((gv.Points, gv.Path, gv.Polygons), subsets))
        if not category:
            built = [
                element_type(
                    subset,
                    kdims=element_kdims,
                    vdims=element_vdims,
                    group=self.group,
                    label=self.label,
                )
                for element_type, subset in typed_subsets
            ]
        else:
            col = category
            if categories is None:
                col, categories = self._resolve_category(category)

            # Each category value takes its rows from the ready-made subset
            # with one mask, and the index is reset so that each element's
            # backing GeoDataFrame has sequential 0-based labels: the popup
            # looks rows up by position (see _source_df_for_element), and a
            # caller may read element.data positionally as well.
            #
            # Rows whose category value is missing get one more element per
            # geometry type, labelled ``_MISSING_LABEL`` (review finding
            # R-06). These elements come after all the real-value elements
            # of every geometry type, so that the legend, which follows the
            # order of the elements, lists ``_MISSING_LABEL`` last.
            built = []
            built_missing = []
            for element_type, subset in typed_subsets:
                values = subset[col]
                built.extend(
                    element_type(
                        subset[values == c].reset_index(drop=True),
                        kdims=element_kdims,
                        vdims=element_vdims,
                        group=self.group,
                        label=str(c),
                    )
                    for c in categories
                )
                missing = values.isna()
                if missing.any():
                    built_missing.append(
                        element_type(
                            subset[missing].reset_index(drop=True),
                            kdims=element_kdims,
                            vdims=element_vdims,
                            group=self.group,
                            label=self._MISSING_LABEL,
                        )
                    )
            built += built_missing

        elements = [e for e in built if bool(e)]
        elements.insert(0, gv.WMTS(self.tile_url))
        return elements

    @staticmethod
    def _tooltip_columns_missing_from(
        tooltips: list | tuple | str | None, names: list[str]
    ) -> list[str]:
        """Return the columns that *tooltips* names and *names* does not hold.

        Columns are found the way HoloViews and Bokeh read them: every
        ``@name`` and ``@{name}`` in the reference of a ``(label,
        reference)`` pair or in HTML text, number formats such as
        ``@{val}{0.0}`` included; and a plain string entry without a ``$``,
        which names one column, with or without the ``@``. ``$x`` and the
        like name no column. Any other kind of value names none either; it
        is left for HoloViews to accept or refuse.

        Parameters
        ----------
        tooltips:
            A ``hover_tooltips`` value: a list, HTML text or nothing.
        names : list[str]
            The column names that are allowed.

        Returns
        -------
        list[str]
            The missing names, each once, in the order they are named.
        """
        # A reference to an allowed column is recognised by its exact name,
        # because a name may hold spaces or braces.
        allowed = [
            rf"@\{{{re.escape(name)}\}}|@{re.escape(name)}(?!\w)"
            for name in sorted(names, key=len, reverse=True)
        ]

        def _in_text(text: str) -> list[str]:
            if allowed:
                text = re.sub("|".join(allowed), " ", text)
            found = re.findall(r"@\{(.+?)\}|@(\w+)", text)
            return [braced or bare for braced, bare in found]

        missing: list[str] = []
        if isinstance(tooltips, str):
            missing = _in_text(tooltips)
        elif isinstance(tooltips, (list, tuple)):
            for entry in tooltips:
                if isinstance(entry, (list, tuple)):
                    for reference in entry[1:2]:
                        if isinstance(reference, str):
                            missing += _in_text(reference)
                elif isinstance(entry, str):
                    if "$" in entry:
                        missing += _in_text(entry)
                        continue
                    braced = re.fullmatch(r"@\{(.+)\}", entry.strip())
                    name = braced.group(1) if braced else entry.strip().lstrip("@")
                    if name not in names and entry not in names:
                        missing.append(name)
        return list(dict.fromkeys(missing))

    def _reconcile_tooltips_with_vdims(self, geom_opts: dict) -> dict:
        """Return ``geom_opts`` with ``hover_tooltips`` that ``vdims`` allows.

        With ``vdims`` set, the elements hold only those columns, so own
        tooltips that name any other column cannot be shown. They are then
        replaced as a whole with the tooltips made from ``vdims``, or
        removed for ``vdims=[]``, and one ``UserWarning`` names the columns
        that are missing from ``vdims``. Every other ``hover_tooltips``
        value, an empty one included, is kept as given (see
        ``_tooltip_columns_missing_from``).

        Parameters
        ----------
        geom_opts:
            A geometry opts dict (e.g. ``self.point_opts``).

        Returns
        -------
        dict
            Either the original dict (no change needed) or a shallow copy with
            ``hover_tooltips`` replaced or removed.
        """
        if self.vdims is None or "hover_tooltips" not in geom_opts:
            return geom_opts
        vdim_names = self._element_vdims()
        missing = self._tooltip_columns_missing_from(
            geom_opts["hover_tooltips"], vdim_names
        )
        if not missing:
            return geom_opts
        outcome = "replaced to match vdims" if vdim_names else "removed"
        warnings.warn(
            f"hover_tooltips column references {missing!r} do not match "
            f"vdims {vdim_names!r}. Tooltips have been {outcome}.",
            UserWarning,
            stacklevel=4,
        )
        kept = {k: v for k, v in geom_opts.items() if k != "hover_tooltips"}
        if vdim_names:
            kept["hover_tooltips"] = self._build_default_tooltips()
        return kept

    def _should_include_hover(self, user_opts: dict) -> bool:
        """Return True when hover should be injected for a geometry element.

        Returns False when:
        - ``self.hover`` is False (global suppression),
        - the user's opts contain a ``tools`` list that does not include ``"hover"``
          (per-geometry suppression), or
        - ``vdims`` is an empty list, so there is nothing to show, unless the
          user asked for hover: ``"hover"`` in their ``tools``, or
          ``hover_tooltips`` of their own. *user_opts* must have been through
          ``_reconcile_tooltips_with_vdims``, which leaves only tooltips that
          name no column (such as ``$x``).
        """
        if not self.hover:
            return False
        user_tools = user_opts.get("tools")
        if user_tools is not None:
            return "hover" in user_tools
        return self.vdims != [] or bool(user_opts.get("hover_tooltips"))

    def _should_include_popup(self, user_opts: dict) -> bool:
        """Return True when the popup tap tool should be injected for an element.

        Returns False when:
        - ``self.popup`` is False (global suppression),
        - ``vdims`` is an empty list, so there is nothing to show, or
        - the user's opts contain a ``tools`` list that does not include ``"tap"``
          (per-geometry suppression).
        """
        if not self.popup or self.vdims == []:
            return False
        user_tools = user_opts.get("tools")
        return user_tools is None or "tap" in user_tools

    @staticmethod
    def _strip_hover_tool_hook(plot, _element) -> None:
        """Bokeh hooks callback that removes the auto-added HoverTool.

        Used on ``gv.Path`` opts when ``popup=True`` and hover is suppressed.
        On the fast route for lines (``_uses_fast_lines``) no hover tool is
        made for the lines, but the hook is still attached in that case,
        because it removes *every* hover tool on the figure, those of other
        elements included (review finding R-33, open), and leaving it out
        would change what a caller sees.
        Setting ``hover_tooltips`` is required to force Bokeh's per-segment CDS
        split (so tap popups anchor to the tapped segment), but it also adds a
        HoverTool to the figure. This hook removes that HoverTool so no
        tooltip is visible when the user has chosen ``hover=False``.
        """
        fig = plot.handles.get("plot")
        if fig is None:
            return
        fig.tools = [t for t in fig.tools if type(t).__name__ != "HoverTool"]
        toolbar = getattr(fig, "toolbar", None)
        if toolbar is not None:
            toolbar.tools = [
                t for t in toolbar.tools if type(t).__name__ != "HoverTool"
            ]

    def _simple_line_tooltips(self, tooltips: Any) -> bool:
        """Say whether a caller's line ``hover_tooltips`` can be used as given.

        HoloViews rewrites most forms of ``hover_tooltips`` before it makes
        its hover tool (``"@name"`` becomes ``"@{name}"``, ``"$x"`` gets a
        formatter, ``"$label"`` is replaced, a string is treated as HTML).
        The one form it leaves alone is a list of ``(label, "@{column}")``
        pairs that name data columns, which is also the form of the
        default tooltips. Only that form can take the fast route.

        Parameters
        ----------
        tooltips:
            The caller's ``hover_tooltips`` value.

        Returns
        -------
        bool
            ``True`` for a non-empty list of ``(label, reference)`` pairs
            whose references are exactly what ``_tooltip_reference`` gives
            for a non-geometry column of ``geodataframe``.
        """
        gdf = self.geodataframe
        if gdf is None or not isinstance(tooltips, list) or not tooltips:
            return False
        references = {
            self._tooltip_reference(c)
            for c in gdf.columns
            if isinstance(c, str) and gdf[c].dtype.name != "geometry"
        }
        return all(
            isinstance(entry, tuple)
            and len(entry) == 2
            and isinstance(entry[0], str)
            and "$" not in entry[0]
            and "@" not in entry[0]
            and isinstance(entry[1], str)
            and entry[1] in references
            for entry in tooltips
        )

    def _uses_fast_lines(self, user_opts: dict) -> bool:
        """Say whether line elements with these options take the fast route.

        On the fast route a ``gv.Path`` element carries no hover option, so
        HoloViews draws it one row per line, which is quick, and
        ``_cut_lines_hook`` then cuts the drawn lines into segments (review
        finding R-23). The route applies when the only things that ask for
        per-segment data are ``GVPlot``'s own: its default hover, the split
        it needs for the popup, and its own category colour.

        The slow route (HoloViews makes the per-segment data itself, at
        several milliseconds per line) is kept, exactly as it was, when the
        caller's line options would make HoloViews split the data anyway or
        need a hover tool that only HoloViews can build:

        - a ``HoverTool`` object, ``'vline'`` or ``'hline'`` among ``tools``,
          or ``'hover'`` there while the ``hover`` parameter is ``False``
          (the caller's own hover tool); ``'hover'`` there more than once,
          a ``tools`` value that is not a list, or ``default_tools``;
        - a ``hover.`` entry in ``backend_opts``, in ``line_opts``,
          ``point_opts``, ``polygon_opts`` or ``overlay_opts``;
        - an option whose value is a ``dim`` expression, a ``Dimension`` or
          the name of a column (a colour or line style taken from the
          data), or the ``color_index`` option;
        - ``hover_mode`` or ``hover_formatters``;
        - ``hover_tooltips`` in any form other than a list of
          ``(label, "@{column}")`` pairs naming data columns (see
          ``_simple_line_tooltips``), or given while hover is off for
          lines, or left empty while hover is on;
        - hover on for lines with no column to show (HoloViews then shows
          the position of the pointer).

        Parameters
        ----------
        user_opts:
            The caller's line options (``line_opts``), after
            ``_reconcile_tooltips_with_vdims``.

        Returns
        -------
        bool
            ``True`` when the fast route applies.
        """
        if not self._FAST_LINES:
            return False
        tools = user_opts.get("tools") or []
        # A ``tools`` value that is not a list is left for HoloViews to
        # refuse; a doubled ``'hover'`` and the caller's own
        # ``default_tools`` change which tools HoloViews makes.
        if not isinstance(tools, list) or tools.count("hover") > 1:
            return False
        if "default_tools" in user_opts:
            return False
        # A ``hover.`` backend option is applied by HoloViews to the hover
        # tool it made itself. Given for points or polygons it can still
        # depend on the lines' tool (with the popup on and hover off it is
        # resolved while the lines' forced tool exists), so it keeps the
        # slow route wherever it is given.
        for options in (
            user_opts,
            self.overlay_opts,
            self.point_opts,
            self.polygon_opts,
        ):
            backend = options.get("backend_opts")
            if isinstance(backend, dict) and any(
                isinstance(key, str) and key.startswith("hover") for key in backend
            ):
                return False
        if any(
            isinstance(tool, HoverTool) or tool in ("vline", "hline") for tool in tools
        ):
            return False
        if user_opts.get("color_index") is not None:
            return False
        if user_opts.get("hover_mode") or user_opts.get("hover_formatters"):
            return False
        gdf = self.geodataframe
        columns = set() if gdf is None else set(gdf.columns)
        passed_on = ("hover_tooltips", "tools", "hooks", "backend_opts")
        for key, value in user_opts.items():
            if key in passed_on:
                continue
            if isinstance(value, (dim, hv.Dimension)):
                return False
            if isinstance(value, str) and value in columns:
                return False
        include_hover = self._should_include_hover(user_opts)
        if "hover" in tools and not include_hover:
            return False
        if "hover_tooltips" in user_opts:
            own = user_opts["hover_tooltips"]
            if own:
                if not include_hover or not self._simple_line_tooltips(own):
                    return False
            elif include_hover:
                return False
        elif include_hover and not self._build_default_tooltips():
            return False
        return True

    @staticmethod
    def _is_cut_hook(hook: Any) -> bool:
        """Say whether *hook* is ``_cut_lines_hook`` as ``GVPlot`` attaches it."""
        return (
            isinstance(hook, functools.partial) and hook.func is GVPlot._cut_lines_hook
        )

    @staticmethod
    def _drawn_line_rows(plot, element, drawn: int) -> np.ndarray | None:
        """Return which row of ``element.data`` each drawn line came from.

        Normally every row is drawn, in order. GeoViews' projection step
        can leave a line out (one it cannot project); the rows it keeps are
        then found by running that step again on the geometry alone.

        Parameters
        ----------
        plot:
            The HoloViews plot of the line element.
        element : gv.Path
            The element being drawn.
        drawn : int
            The number of lines in the drawn data source.

        Returns
        -------
        numpy.ndarray or None
            One row position per drawn line, or ``None`` when the drawn
            data does not hold one row per line (something other than
            ``GVPlot`` has already split it).
        """
        frame = element.data
        if drawn == len(frame):
            return np.arange(drawn)
        operation = getattr(plot, "_project_operation", None)
        projection = getattr(plot, "projection", None)
        if operation is None or projection is None:
            return None
        try:
            slim = gv.Path(
                gpd.GeoDataFrame(
                    {"_gvw_row": np.arange(len(frame))},
                    geometry=frame.geometry.to_numpy(),
                    crs=frame.crs,
                ),
                vdims=["_gvw_row"],
                crs=element.crs,
            )
            kept = operation(slim, projection=projection).data["_gvw_row"]
        except Exception:  # noqa: BLE001 - any failure means "leave it alone"
            return None
        rows = np.asarray(kept, dtype=int)
        return rows if len(rows) == drawn else None

    @staticmethod
    def _line_column_values(frame, names: list[str], rows: np.ndarray) -> dict:
        """Return one value per drawn line for each column, as HoloViews has it.

        On the slow route the values reach the data source by a long way
        round: GeoViews turns every row into a dictionary, builds a new
        frame from the dictionaries (so pandas works the column types out
        again), reads that frame row by row, and HoloViews makes one small
        array per line from each value and joins them. Each stage can
        change how a value is held (a category becomes text, an integer
        column with a gap becomes floats, a date becomes a ``Timestamp``
        object), and the stacks differ in the details. The same stages are
        gone through here, once per line and column, so that the result is
        the same whatever pandas and NumPy do.

        Parameters
        ----------
        frame : geopandas.GeoDataFrame
            The element's data.
        names : list[str]
            The columns wanted.
        rows : numpy.ndarray
            The row position of each drawn line (``_drawn_line_rows``).

        Returns
        -------
        dict
            ``{name: array}`` with one entry per drawn line.
        """
        if not names:
            return {}
        if not len(rows):
            return {name: [] for name in names}
        # The geometry column is taken along so that, as on the slow route,
        # a row is always read as a row of objects (a row of numbers alone
        # would turn its integers into floats).
        geometry = frame.geometry.name
        wanted = list(dict.fromkeys([*names, geometry]))
        table = pd.DataFrame(frame[wanted])
        if len(rows) != len(table):
            table = table.iloc[rows]
        rebuilt = pd.DataFrame(table.to_dict("records"))
        read_by_row = np.asarray(rebuilt.values, dtype=object)
        position = {name: i for i, name in enumerate(rebuilt.columns)}

        def _one(value: Any) -> np.ndarray:
            held = np.array(value)
            if held.ndim == 0:
                return held.reshape(1)
            # Not a single value (a tuple, say): keep it whole.
            whole = np.empty(1, dtype=object)
            whole[0] = value
            return whole

        return {
            name: np.concatenate(
                [_one(value) for value in read_by_row[:, position[name]]]
            )
            for name in names
        }

    @staticmethod
    def _add_line_hover(plot, element, tooltips: list) -> None:
        """Give the cut lines of ``_cut_lines_hook`` their hover tool.

        The tool is the one HoloViews would have made from the same
        ``hover_tooltips``: a column reference is rewritten to the name the
        column has in the data source, a date column gets the date format
        and formatter, and the tool is tagged ``hv_created``. Where the
        figure already has a hover tool with the same tooltips (from the
        points, the polygons or another line element of the overlay), the
        lines join that tool, as HoloViews arranges it; otherwise a new
        tool is placed where HoloViews puts its own, after the zoom tools.

        When the hook runs again (another frame of a ``HoloMap`` or
        ``DynamicMap``), a tool that already holds the lines keeps them and
        no other is added, even if HoloViews has rewritten its tooltips in
        the meantime. See also ``_leave_own_hover_tool``.

        In a ``DynamicMap`` whose lines come and go, HoloViews makes a new
        renderer each time they come back and keeps the old one, hidden.
        The new lines take over a hover tool that holds only such hidden
        line renderers, so that the tools do not pile up. Only renderers
        that were visible when they got their tool count as such; lines
        the caller draws hidden (``visible=False``) keep their tool.
        """
        figure = plot.handles.get("plot")
        renderer = plot.handles.get("glyph_renderer")
        source = plot.handles.get("source")
        if figure is None or renderer is None or source is None:
            return
        shown = []
        for label, reference in tooltips:
            for vdim in element.vdims:
                alias = f"@{{{dimension_sanitizer(vdim.name)}}}"
                if f"@{vdim.label}" in reference:
                    reference = reference.replace(f"@{vdim.label}", alias)
                elif f"@{{{vdim.label}}}" in reference:
                    reference = reference.replace(f"@{{{vdim.label}}}", alias)
            shown.append((label, reference))
        date_keys = [
            f"@{{{key}}}"
            for key, values in source.data.items()
            if len(values)
            and (
                isinstance(values[0], datetime_types)
                or (isinstance(values[0], np.ndarray) and values[0].dtype.kind == "M")
            )
        ]

        def _with_date_format(pairs: list) -> list:
            return [
                (label, ref + "{%F %T}" if ref in date_keys else ref)
                for label, ref in pairs
            ]

        def _plain(pairs: Any) -> tuple | None:
            if not isinstance(pairs, (list, tuple)):
                return None
            try:
                return tuple(
                    (label, ref.replace("{%F %T}", "")) for label, ref in pairs
                )
            except (AttributeError, TypeError, ValueError):
                return None

        # A hover tool that already holds the lines keeps them, whatever its
        # tooltips have become: on another frame of a ``HoloMap`` or
        # ``DynamicMap`` HoloViews 1.21 rewrites the shared tool's tooltips,
        # and a second tool for the same lines would show a second box.
        def _left_over(tool: Any) -> bool:
            # A hover tool that holds nothing but line renderers that were
            # shown when they got it and are hidden now: lines of an
            # earlier frame that are gone. Lines the caller drew hidden
            # were never shown, so their tool is not taken for one.
            held = tool.renderers
            return (
                isinstance(held, (list, tuple))
                and bool(held)
                and all(
                    type(getattr(r, "glyph", None)).__name__ == "MultiLine"
                    and not r.visible
                    and r in GVPlot._SHOWN_LINE_RENDERERS
                    for r in held
                )
            )

        if renderer.visible:
            GVPlot._SHOWN_LINE_RENDERERS.add(renderer)

        wanted = _plain(shown)
        holders = [
            tool
            for tool in figure.tools
            if isinstance(tool, HoverTool)
            and tool.renderers != "auto"
            and renderer in tool.renderers
        ]
        if holders:
            # The caller's hooks are lent a tool with the lines' own
            # tooltips, as on the slow route: one on the figure if there
            # is one, otherwise a stand-in that is not on the figure (on
            # the slow route the lines' own tool is not on it either).
            same = [tool for tool in holders if _plain(tool.tooltips) == wanted]
            stand_in = HoverTool(
                tooltips=_with_date_format(shown),
                formatters=dict.fromkeys(date_keys, "datetime"),
                renderers=[renderer],
                tags=["hv_created"],
            )
            GVPlot._lend_hover_handle(plot, same[0] if same else stand_in)
            return
        for tool in figure.tools:
            if not isinstance(tool, HoverTool) or _plain(tool.tooltips) != wanted:
                continue
            if "hv_created" in tool.tags:
                tool.tooltips = _with_date_format(list(tool.tooltips))
                tool.formatters = {
                    **tool.formatters,
                    **dict.fromkeys(date_keys, "datetime"),
                }
            joined = [] if tool.renderers == "auto" else list(tool.renderers)
            if _left_over(tool):
                # The tool of lines that an earlier frame of a
                # ``DynamicMap`` showed and this one does not: it becomes
                # the tool of these lines.
                tool.renderers = [renderer]
                GVPlot._lend_hover_handle(plot, tool)
                return
            if renderer not in joined:
                tool.renderers = [*joined, renderer]
            spare = [
                other
                for other in figure.tools
                if other is not tool
                and isinstance(other, HoverTool)
                and _plain(other.tooltips) == wanted
                and _left_over(other)
            ]
            if spare:
                # Reused, so that hover tools do not pile up when lines
                # come and go from frame to frame.
                spare[0].renderers = [renderer]
            else:
                GVPlot._leave_own_hover_tool(
                    plot,
                    HoverTool(
                        tooltips=_with_date_format(shown),
                        formatters=dict.fromkeys(date_keys, "datetime"),
                        renderers=[renderer],
                        tags=["hv_created"],
                    ),
                )
            GVPlot._lend_hover_handle(plot, tool)
            return
        hover = HoverTool(
            tooltips=_with_date_format(shown),
            formatters=dict.fromkeys(date_keys, "datetime"),
            renderers=[renderer],
            tags=["hv_created"],
        )
        leading = ("WheelZoomTool", "BoxZoomTool", "ZoomInTool", "ZoomOutTool")
        tools = list(figure.tools)
        position = 0
        while position < len(tools) and (
            type(tools[position]).__name__ in leading
            or isinstance(tools[position], HoverTool)
        ):
            position += 1
        figure.tools = [*tools[:position], hover, *tools[position:]]
        GVPlot._lend_hover_handle(plot, hover)

    @staticmethod
    def _leave_own_hover_tool(plot, own) -> None:
        """Let GeoViews do with the lines' own hover tool what it always did.

        On the slow route every line element has a hover tool of its own
        besides the one it shares with the rest of the overlay. What becomes
        of it is GeoViews' business and differs by version: GeoViews 1.16
        leaves it on the figure (a duplicate that shows the same tooltips,
        until another frame of a ``HoloMap`` or ``DynamicMap`` rewrites the
        shared tool), GeoViews 1.14 does not. Rather than copy either rule,
        the tool is handed to GeoViews' own step, so the figure ends up with
        the hover tools the slow route gives it on the installed version.
        """
        handles = plot.handles
        process = getattr(plot, "_postprocess_hover", None)
        if process is None or "hover" in handles:
            return
        handles["hover"] = own
        try:
            process(handles["glyph_renderer"], handles["source"])
        except Exception:  # noqa: BLE001, S110
            # The shared tool already has the lines; their tooltip works.
            pass
        finally:
            handles.pop("hover", None)

    @staticmethod
    def _lend_hover_handle(plot, tool) -> None:
        """Let the caller's hooks find the lines' hover tool where it always was.

        HoloViews keeps a plot's hover tool in ``plot.handles["hover"]``,
        and a caller's hook may look for it there. On the fast route the
        tool is put there for as long as the element's hooks run;
        ``_release_hover_handle_hook``, the last of them, takes it away
        again. It must not stay: HoloViews takes a hover tool in the
        handles to mean that it has to prepare the per-segment data itself
        the next time the element is drawn.
        """
        plot.handles["hover"] = tool
        plot.handles["_gvw_hover"] = True

    @staticmethod
    def _release_hover_handle_hook(plot, _element) -> None:
        """Bokeh hooks callback that ends ``_lend_hover_handle``.

        Only a handle that ``GVPlot`` put there is removed; a hover tool
        HoloViews made itself is left alone.
        """
        if plot.handles.pop("_gvw_hover", False):
            plot.handles.pop("hover", None)

    @staticmethod
    def _cut_lines_hook(
        plot, element, tooltips=None, columns=True, hidden=None
    ) -> None:
        """Bokeh hooks callback that cuts drawn lines into segments.

        This is the fast route for lines (review finding R-23). HoloViews
        has drawn the element with one data-source row per line, which is
        quick. In one pass over all the lines this hook replaces that data
        with one row per pair of consecutive vertices, which is what
        HoloViews itself produces, far more slowly, when a line element
        has a hover tool. Hover and tap then report the segment under the
        pointer, as they always did, and the popup's row lookup
        (``_build_popup_callback``) applies unchanged because the rows
        are the same rows.

        ``GVPlot`` attaches the hook with ``functools.partial``, first
        among the line hooks, so that the caller's own hooks see the cut
        data as they did before.

        Parameters
        ----------
        plot:
            The HoloViews plot of the line element.
        element : gv.Path
            The element being drawn.
        tooltips : list, optional
            ``(label, reference)`` pairs for the hover tool, or ``None``
            for no hover tool (hover is off for lines).
        columns : bool, optional
            Whether to add the element's value columns to the data source.
            ``False`` only when neither hover nor the popup is on.
        hidden : list, optional
            Given when the popup is on and hover is off for lines: the
            tooltips of a hover tool that is not put on the figure and is
            only lent to the caller's hooks through
            ``plot.handles["hover"]``, where the slow route had its
            forced, stripped tool.

        Notes
        -----
        Nothing is done when HoloViews has already split the data itself,
        which it does if hover options were added to the element after
        ``GVPlot`` returned it, or when the drawn data does not hold one
        row per line for any other reason. Running the hook again on data
        it has already cut changes nothing; when HoloViews has drawn new
        data (another frame of a ``HoloMap`` or ``DynamicMap``), the new
        data is cut.

        The hook lives in the element's ``hooks`` option. A caller who
        *replaces* that option after ``GVPlot`` returned the element
        (``element.opts(hooks=[...])``) removes it: the lines then have no
        tooltip and the popup rows no longer match the drawn rows. Hooks
        belong in ``line_opts``, or are added to the existing list.

        The hook needs only the plot and the element, not the ``GVPlot``
        that built the element.
        """
        handles = plot.handles
        source = handles.get("source")
        if source is None or "hover" in handles:
            return
        data = source.data
        if "xs" not in data or "ys" not in data:
            return
        names = (
            [dimension_sanitizer(vd.name) for vd in element.vdims] if columns else []
        )
        xs, ys = data["xs"], data["ys"]
        # The data is the hook's own work only if it is the very list the
        # hook put there. When HoloViews draws another frame it puts new
        # lists in, whatever their length (a count alone can coincide).
        if xs is not handles.get("_gvw_cut_xs"):
            rows = GVPlot._drawn_line_rows(plot, element, len(xs))
            if rows is None:
                return
            lengths = np.fromiter((len(x) for x in xs), dtype=int, count=len(xs))
            total = int(lengths.sum())
            if total:
                all_x = np.concatenate([np.asarray(x, dtype=float) for x in xs])
                all_y = np.concatenate([np.asarray(y, dtype=float) for y in ys])
            else:
                all_x = all_y = np.empty(0)
            starts_segment = np.ones(total, dtype=bool)
            starts_segment[np.cumsum(lengths)[lengths > 0] - 1] = False
            first = np.flatnonzero(starts_segment)
            per_line = np.maximum(lengths - 1, 0)
            cut = {
                # Plain lists: Bokeh writes a small array for each segment
                # with a header several times the size of its two numbers.
                "xs": np.stack([all_x[first], all_x[first + 1]], axis=1).tolist(),
                "ys": np.stack([all_y[first], all_y[first + 1]], axis=1).tolist(),
            }
            values = GVPlot._line_column_values(
                element.data, [vd.name for vd in element.vdims] if columns else [], rows
            )
            for name, vdim in zip(names, element.vdims):
                column = values[vdim.name]
                column = np.repeat(column, per_line) if len(column) else []
                # HoloViews turns text arrays into lists before it runs
                # the hooks (its ``dtype_fix_hook``); so does this.
                if getattr(column, "dtype", None) is not None and (
                    column.dtype.kind == "U"
                ):
                    column = column.tolist()
                cut[name] = column
            source.data = cut
            handles["_gvw_cut_xs"] = source.data["xs"]
        if tooltips:
            GVPlot._add_line_hover(plot, element, tooltips)
        elif hidden:
            # Popup on, hover off: on the slow route a caller's hook finds
            # the forced hover tool here, already taken off the figure.
            renderer = handles.get("glyph_renderer")
            GVPlot._lend_hover_handle(
                plot,
                HoverTool(
                    tooltips=list(hidden),
                    renderers="auto" if renderer is None else [renderer],
                    tags=["hv_created"],
                ),
            )

    @staticmethod
    def _popup_stylesheet_hook(plot, _element) -> None:
        """Bokeh hooks callback that keeps the popup's close button visible.

        Adds ``_POPUP_BOX_STYLESHEET`` to the figure's stylesheets (review
        finding R-09). The rule is appended to whatever stylesheets the
        figure already has, so a caller's own are kept, and it is added only
        once however many elements share the figure.

        The hook is set on every geometry type that has the popup, so that
        elements from ``to_elements()`` carry it, and on the overlay, where
        it runs after all elements have been drawn. Within each of those it
        runs after the caller's own hooks.

        HoloViews applies ``backend_opts`` after the hooks, so a caller's
        ``backend_opts={"plot.stylesheets": [...]}`` would replace the rule;
        ``_build_element_opts`` therefore also adds the rule to such a list
        (see ``_with_popup_rule`` there).

        Notes
        -----
        ``GVPlot`` can only add the rule to what it builds. The caller's
        stylesheets are kept but the rule is lost, so the "x" may again be
        hard to see on a dark page, when the figure's stylesheets are set
        last by something the rule was not added to:

        - a ``plot.stylesheets`` option, or a hook that replaces the
          figure's stylesheets, added with ``.opts(...)`` to an overlay or
          element *after* ``GVPlot`` returned it, or put on the caller's own
          overlay of ``to_elements()``;
        - in the caller's own overlay of ``to_elements()``, a geometry type
          that opted out of ``'tap'``, carries a ``plot.stylesheets`` option
          or such a hook, and is drawn last;
        - an element that did not come from ``GVPlot``, carries a
          ``plot.stylesheets`` option and is drawn last.

        In each case add ``GVPlot._POPUP_BOX_STYLESHEET`` to that list.
        """
        fig = plot.handles.get("plot")
        if fig is None:
            return
        rule = GVPlot._POPUP_BOX_STYLESHEET
        if rule not in fig.stylesheets:
            fig.stylesheets = [*fig.stylesheets, rule]

    def _element_vdims(self) -> list[str] | None:
        """Return vdims as bare column-name strings for safe element construction.

        holoviews Dimension.__eq__ compares labels only (not names). When a
        dim() expression references a column by name, it creates a Dimension
        whose label equals the column name. If the element's stored Dimension
        carries a custom label (label != name), get_dimension() returns None
        and raises AttributeError inside GeoPandasInterface.isscalar. Stripping
        custom labels here ensures name == label on all element dimensions, so
        dim('col_name') lookups always succeed.
        """
        if not self.vdims:
            return self.vdims
        return [
            v if isinstance(v, str) else v[0] if isinstance(v, tuple) else v.name
            for v in self.vdims
        ]

    def _polygon_user_colours(self, user_opts: dict) -> tuple[bool, bool]:
        """Say whether the user gave a polygon ``color`` and ``fill_color``.

        Only a value HoloViews can draw as a colour on both supported stacks
        counts: a fixed colour or a ``dim`` expression. The following do not
        count, so they are passed through untouched and behave as they
        always did:

        - a ``color`` of ``None``;
        - any ``hv.Cycle``;
        - a string that names a column of ``geodataframe`` (HoloViews reads
          that as "colour by this column", not as a colour);
        - anything at all when the user also set the ``color_index`` plot
          option (HoloViews before 1.20) to a value other than ``None``,
          because the user is then steering the shading themselves.

        ``fill_color=None`` does count: it means "no fill". One case is left
        as it always was: in ``to_overlay()`` a ``dim`` expression given as
        ``color`` still fills the polygons even next to ``fill_color=None``.

        Parameters
        ----------
        user_opts:
            The user's polygon options (``polygon_opts``).

        Returns
        -------
        tuple[bool, bool]
            ``(has_color, has_fill_color)``.
        """
        if user_opts.get("color_index") is not None:
            return False, False
        columns = set() if self.geodataframe is None else set(self.geodataframe.columns)

        def _undrawable(value: Any) -> bool:
            if isinstance(value, hv.Cycle):
                return True
            return isinstance(value, str) and value in columns

        color = user_opts.get("color")
        has_color = color is not None and not _undrawable(color)
        has_fill = "fill_color" in user_opts and not _undrawable(
            user_opts["fill_color"]
        )
        return has_color, has_fill

    def _polygon_colour_opts(self, user_opts: dict) -> dict:
        """Return the extra options that make a user polygon colour take effect.

        By default HoloViews shades polygons by their first value dimension,
        and that shading overrides a fixed ``fill_color`` (and, before
        HoloViews 1.20, a fixed ``color`` as well). Two things switch the
        shading off, depending on the HoloViews version, and both leave the
        outline colour alone:

        - the ``color_index`` plot option set to ``None``, where the option
          still exists;
        - a ``color`` style option that is neither a ``Cycle`` nor ``None``,
          so the user's ``fill_color`` is repeated as ``color`` when the user
          gave no usable ``color``. The explicit ``fill_color`` still decides
          the fill; for ``fill_color=None`` (no fill) a placeholder is used.

        Nothing is returned when the user gave neither a ``color`` nor a
        ``fill_color`` that counts (see ``_polygon_user_colours``), so the
        default look, and the handling of ``None`` and ``Cycle`` values, are
        unchanged.

        Parameters
        ----------
        user_opts:
            The user's polygon options (``polygon_opts``).

        Returns
        -------
        dict
            Options to merge in *after* the user's own options. They never
            replace a ``color`` that counts or a ``color_index`` the user set.
        """
        has_color, has_fill = self._polygon_user_colours(user_opts)
        if not has_color and not has_fill:
            return {}
        extra: dict = {}
        plot_class = hv.Store.registry.get("bokeh", {}).get(gv.Polygons)
        if (
            plot_class is not None
            and "color_index" in plot_class.param
            and "color_index" not in user_opts
        ):
            extra["color_index"] = None
        if not has_color:
            fill = user_opts["fill_color"]
            if not isinstance(fill, dim):
                extra["color"] = "black" if fill is None else fill
        return extra

    def _assert_category_in_vdims(self, col: str) -> None:
        """Raise ValueError if vdims is set but does not include the category column.

        When vdims is None, GeoViews infers all columns as value dimensions and the
        dim().categorize() colour transform works without restriction.
        """
        if self.vdims is None:
            return
        vdim_names = [
            v if isinstance(v, str) else (v[0] if isinstance(v, tuple) else v.name)
            for v in self.vdims
        ]
        if col not in vdim_names:
            raise ValueError(
                f"Category column {col!r} is not declared in vdims {vdim_names!r}. "
                f"Add {col!r} to vdims so the colour dimension transform can be "
                f"applied."
            )

    @staticmethod
    def _path_data_is_split(element) -> bool:
        """Say whether HoloViews will draw a ``gv.Path`` one row per segment.

        HoloViews gives a line element's Bokeh data source either one row
        per line or one row per line *segment*, and a tap reports the index
        of the row. This method works out which it will be from the options
        the element carries, with the same rule as
        ``holoviews.plotting.bokeh.path.PathPlot.get_data``, so that nothing
        has to be drawn to find out (review finding R-04).

        The data is split per segment when any of these holds:

        - the element is on the fast route: among its hooks is
          ``_cut_lines_hook``, which cuts the drawn lines into segments
          (review finding R-23);
        - the plot will have a hover tool: ``'hover'``, ``'vline'``,
          ``'hline'`` or a ``HoverTool`` object among its tools, or a
          non-empty ``hover_tooltips``. This is the same in every supported
          HoloViews version;
        - a line style option is a ``dim`` expression, or names a dimension
          of the element (a column);
        - the ``color`` option names a dimension of the element, or, where
          the ``color_index`` plot option still exists, that option is set.

        The last two rules changed in HoloViews 1.22 and both forms are
        followed here: up to 1.21 a colour column whose value is the same
        along each line does not split the data by itself, and a ``color``
        that names a column is not counted as a style mapping.

        Parameters
        ----------
        element : gv.Path
            A line element with its options already applied.

        Returns
        -------
        bool
            ``True`` when the rendered data source has one row per segment.

        Notes
        -----
        Options or streams added to the element after ``GVPlot`` returned it
        are not seen, here or by the popup that was built from the answer.
        ``tests/test_gvplot_popup.py`` compares this answer with real
        renders for each way of asking for hover and colour.
        """
        plot_class = hv.Store.registry["bokeh"][type(element)]
        plot_opts = hv.Store.lookup_options("bokeh", element, "plot").kwargs
        style = hv.Store.lookup_options("bokeh", element, "style")[0]

        def _plot_option(name: str, fallback: Any) -> Any:
            if name in plot_opts:
                return plot_opts[name]
            return getattr(plot_class, name, fallback)

        # Fast route (R-23): the hook cuts the drawn lines into segments.
        hooks = _plot_option("hooks", None) or []
        if any(GVPlot._is_cut_hook(hook) for hook in hooks):
            return True

        tools = [
            *(_plot_option("default_tools", None) or []),
            *(_plot_option("tools", None) or []),
        ]
        if _plot_option("hover_tooltips", None) or any(
            isinstance(tool, HoverTool)
            or (isinstance(tool, str) and tool in ("hover", "vline", "hline"))
            for tool in tools
        ):
            return True

        version = _parse_major_minor(hv.__version__)
        new_rule = version is None or version >= (1, 22)
        expression_types = (dim, hv.Dimension) if new_rule else (dim,)
        nonvectorized = set(getattr(plot_class, "_nonvectorized_styles", ()))

        color = style.get("color")
        color_dim = None
        if isinstance(color, str) and not _validate_style("color", color):
            color_dim = element.get_dimension(color)
        elif new_rule and isinstance(color, hv.Dimension):
            color_dim = (
                element.get_dimension(color.name) if color.name in element else color
            )
        elif "color_index" in plot_class.param:
            color_index = _plot_option("color_index", None)
            if color_index is not None:
                color_dim = element.get_dimension(color_index)

        def _is_mapped(name: str, value: Any) -> bool:
            is_expression = isinstance(value, expression_types)
            is_column = isinstance(value, str) and value in element
            if new_rule:
                return (name not in nonvectorized and is_column) or is_expression
            if name in nonvectorized or not (is_column or is_expression):
                return False
            return is_expression or not (value == color and name == "color")

        style_mapped = any(_is_mapped(name, value) for name, value in style.items())
        if new_rule:
            return bool(color_dim is not None or style_mapped)
        if style_mapped:
            return True
        if color_dim is None:
            return False
        return not element.interface.isunique(element, color_dim, per_geom=True)

    def _source_df_for_element(self, element) -> tuple[pd.DataFrame, np.ndarray | None]:
        """Return the popup's table for an element, and how to look rows up.

        The table has one row per row of the element, without the
        geometry-dtype columns and ``_EXCLUDED_TOOLTIP_COLS``.

        ``Selection1D`` reports the position of the tapped row in the drawn
        data. For points and polygons, and for lines drawn one row per line,
        that is the row of the table. A ``gv.Path`` element is usually drawn
        one row per line segment (see ``_path_data_is_split``); the running
        total of segments then says which line a tapped segment belongs to
        (see ``_build_popup_callback``). The table itself is not repeated
        per segment, which for long lines would take far more memory.

        Nothing is drawn here: whether the data is split is worked out from
        the element's options (review finding R-04).

        Parameters
        ----------
        element : gv.Element
            A geometry element with its options already applied.

        Returns
        -------
        tuple
            ``(table, segment_ends)``. ``segment_ends[i]`` is the number of
            segments drawn for lines 0 to *i* together; it is ``None`` when
            the drawn data has one row per table row.
        """
        gdf = element.data
        excluded = self._EXCLUDED_TOOLTIP_COLS | frozenset(
            c for c in gdf.columns if gdf[c].dtype.name == "geometry"
        )
        df = gdf.drop(columns=[c for c in gdf.columns if c in excluded])
        df = df.reset_index(drop=True)
        if isinstance(element, gv.Path) and self._path_data_is_split(element):
            segments_per_row = self._drawn_segments_per_line(element)
            if (segments_per_row != 1).any():
                return df, np.cumsum(segments_per_row)
        return df, None

    def _drawn_segments_per_line(self, element) -> np.ndarray:
        """Return how many data-source rows each line of a ``gv.Path`` gets.

        Normally a line is drawn as it is and gets one row per segment:
        ``vertex_count - 1``. Three kinds of line do not:

        - A line that leaves the area the map projection can show is cut
          there by GeoViews into several pieces, which HoloViews joins with
          a gap, and the gap counts as two more rows (review finding R-25).
          These are the lines whose bounds reach the limits of the default
          projection (``_MAP_LATITUDE_REACH``, ``_MAP_LONGITUDE_REACH``).
        - A line with a very long segment, straight in longitude and
          latitude but curved on the map, is given extra points along the
          curve (see ``_bends_on_the_map``).
        - A line whose points are all the same is left out, so it gets none.

        For the first two the count is taken from the geometry GeoViews' own
        projection step returns. Nothing is drawn. When the caller set
        their own ``projection`` option every line is counted that way,
        because its limits and curves are not known here.

        Parameters
        ----------
        element : gv.Path
            A line element with its options already applied.

        Returns
        -------
        numpy.ndarray
            One integer per row of ``element.data``.

        Notes
        -----
        A ``projection`` option set on the element or on an overlay after
        ``GVPlot`` returned it is not seen.
        """
        geometry = element.data.geometry
        segments = geometry.count_coordinates().to_numpy() - 1
        plot_opts = hv.Store.lookup_options("bokeh", element, "plot").kwargs
        projection = plot_opts.get(
            "projection", self.overlay_opts.get("projection", ccrs.GOOGLE_MERCATOR)
        )
        if projection is ccrs.GOOGLE_MERCATOR:
            lat, lon = self._MAP_LATITUDE_REACH, self._MAP_LONGITUDE_REACH
            bounds = geometry.bounds
            beyond = (
                (bounds["minx"] <= -lon)
                | (bounds["maxx"] >= lon)
                | (bounds["miny"] <= -lat)
                | (bounds["maxy"] >= lat)
            ).to_numpy()
            no_length = (
                (bounds["minx"] == bounds["maxx"]) & (bounds["miny"] == bounds["maxy"])
            ).to_numpy()
            segments[no_length] = 0
            rows = np.flatnonzero(
                (beyond | self._bends_on_the_map(geometry)) & ~no_length
            )
        else:
            rows = np.arange(len(segments))
        if not len(rows):
            return segments
        candidates = gv.Path(
            gpd.GeoDataFrame(
                {"_gvw_row": rows},
                geometry=geometry.iloc[rows].to_numpy(),
                crs=element.data.crs,
            ),
            vdims=["_gvw_row"],
            crs=element.crs,
        )
        projected = project_path(candidates, projection=projection).data
        segments[rows] = 0
        for row, geom in zip(projected["_gvw_row"], projected.geometry):
            parts = len(geom.geoms) if hasattr(geom, "geoms") else 1
            segments[row] = max(int(shapely.count_coordinates(geom)) + parts - 2, 0)
        return segments

    @staticmethod
    def _bends_on_the_map(geometry: gpd.GeoSeries) -> np.ndarray:
        """Say which lines may be given extra points by the default projection.

        A segment is straight in longitude and latitude, so on the Web
        Mercator map it is a curve. cartopy adds points to a segment when
        the curve's midpoint lies too far from the straight line between
        its ends: further than the projection's ``threshold`` (about 56 km
        on the map), or somewhat less when that midpoint is nearer to one
        end. The segments found here are those beyond a *quarter* of the
        threshold, so that none is missed; a line named without need is
        only counted the slower way.

        The size of segment this takes depends on where it is: for a
        diagonal one about 32 degrees from the equator, 15 from latitude
        40 and 8 from latitude 70. Horizontal and vertical segments stay
        straight on the map.

        Parameters
        ----------
        geometry : geopandas.GeoSeries
            Lines in longitude/latitude.

        Returns
        -------
        numpy.ndarray
            One boolean per line.
        """
        coords, line = shapely.get_coordinates(geometry.array, return_index=True)
        radius = ccrs.GOOGLE_MERCATOR.x_limits[1] / np.pi
        lon, lat = np.radians(coords).T

        def _northing(latitude: np.ndarray) -> np.ndarray:
            return radius * np.log(np.tan(np.pi / 4 + latitude / 2))

        # Beyond the poles there is no northing; those lines reach the
        # limits of the map and are found by their bounds.
        with np.errstate(divide="ignore", invalid="ignore"):
            y = _northing(lat)
            dx, dy = radius * np.diff(lon), np.diff(y)
            # The midpoint's easting is exactly halfway, so only its
            # northing is off the straight line.
            off = _northing((lat[1:] + lat[:-1]) / 2) - (y[1:] + y[:-1]) / 2
            limit = ccrs.GOOGLE_MERCATOR.threshold / 4
            bent = np.abs(dx * off) > limit * np.hypot(dx, dy)
        bent &= line[1:] == line[:-1]
        bends = np.zeros(len(geometry), dtype=bool)
        bends[line[1:][bent]] = True
        return bends

    def _build_popup_callback(
        self, source_df: pd.DataFrame, segment_ends: np.ndarray | None = None
    ):
        """Build a Selection1D popup callback for the given source DataFrame.

        Column/label selection mirrors ``_build_default_tooltips`` exactly:
        vdims columns only (with their labels) when vdims is set; all
        ``source_df`` columns otherwise.

        Parameters
        ----------
        source_df:
            Non-geometry DataFrame slice for the element (already stripped of
            excluded columns).
        segment_ends:
            For lines drawn one row per segment, the running total of
            segments from ``_source_df_for_element``. ``None`` (default)
            when a tapped position is itself a row of *source_df*.

        Returns
        -------
        callable
            A closure ``popup(index=None, **kwargs) -> Div | None`` suitable
            for ``hv.streams.Selection1D(popup=...)``. The closure returns a
            core ``bokeh.models.Div`` (not a string, and not a Panel pane) on
            purpose. HoloViews wraps the return value with ``panel(...)``: a
            bare HTML string auto-resolves to a ``Markdown`` pane whose
            markdown-it renderer escapes the ``<table>`` markup, and any Panel
            pane (``Markdown`` or ``HTML``) mounts as a *custom Panel model*
            that needs panel.js on the client — on air-gapped systems where
            panel.js never loads, the popup box renders but its content stays
            empty. A ``Div`` mounts as a pure core-Bokeh model tree, so the
            popup content renders wherever the plot itself renders, with
            bokeh.js alone. ``Div`` renders ``text`` as raw HTML by contract;
            ``disable_math=True`` keeps TeX delimiters in the data from
            triggering MathJax processing (and the CDN fetch it implies).

            Because the ``Div`` renders raw HTML, the interpolated label and
            cell values are HTML-escaped with ``html.escape`` to prevent
            markup in the source data from injecting active content into the
            DOM — important when the plot is served client-side (e.g.
            Pyodide/WASM). Only the dynamic values are escaped; the static
            ``<table>``/``<td>`` structure is preserved.
        """
        if self.vdims:
            col_label_pairs = []
            for v in self.vdims:
                if isinstance(v, str):
                    col, label = v, v
                elif isinstance(v, tuple):
                    col, label = v[0], v[1]
                else:
                    col, label = v.name, v.label
                if col in source_df.columns:
                    col_label_pairs.append((col, label))
        else:
            col_label_pairs = [(c, c) for c in source_df.columns]

        label_color = "#26aae1"

        def popup(index=None, **_kwargs) -> Div | None:
            if not index:
                return None
            if segment_ends is not None:
                # The line of segment n is the first whose total exceeds n.
                index = np.searchsorted(segment_ends, index, side="right")
            rows = source_df.iloc[index]
            if isinstance(rows, pd.Series):
                rows = rows.to_frame().T
            # The rows are read one at a time with ``iterrows`` on purpose
            # (review finding R-19, declined in step 004). pandas converts
            # the values of each row as it hands the row out (an integer
            # beside a float prints as a float; dates, durations and
            # intervals get their pandas form), and a faster construction
            # twice printed some of them differently. The cost is about
            # 0.25 s for 5,000 selected rows and a few milliseconds for one.
            rows_html = ""
            for _, row in rows.iterrows():
                for col, label in col_label_pairs:
                    if col in row.index:
                        rows_html += (
                            f"<tr>"
                            f'<td style="text-align:right;font-weight:bold;'
                            f"color:{label_color};"
                            f'padding:0px 1px;border:none;">{escape(str(label))}:</td>'
                            f'<td style="text-align:left;color:black;'
                            f'padding:0px 1px;border:none;">'
                            f"{escape(str(row[col]))}</td>"
                            f"</tr>"
                        )
            if not rows_html:
                return None
            html = (
                f'<table style="border-collapse:collapse;font-size:12px;'
                f'font-family:Arial,sans-serif;border:none;">'
                f"{rows_html}"
                f"</table>"
            )
            return Div(text=html, disable_math=True)

        return popup

    def _attach_popup_streams(self, elements: list) -> None:
        """Create Selection1D popup streams for the geometry elements.

        An element gets a stream unless its geometry type opted out of the
        popup with a ``tools`` list that has no ``'tap'`` in ``point_opts``,
        ``line_opts`` or ``polygon_opts`` (see ``_should_include_popup``).
        The WMTS tile layer and empty elements never get one.

        Each stream is stored on the element itself (``e._gvw_popup_stream``)
        so that the popup travels with the element regardless of the GVPlot
        instance's lifetime.

        Notes
        -----
        ``self._popup_streams`` lists the streams of the **most recent build
        only**: every call to ``to_overlay()``, ``to_category_overlay()`` or
        ``to_elements()`` replaces the list. Overlays and elements returned
        by earlier calls keep working, because each of their streams is still
        held by its own element; they are just no longer listed here. The
        list exists for inspection and testing.
        """
        user_opts_by_type = {
            gv.Points: self.point_opts,
            gv.Path: self.line_opts,
            gv.Polygons: self.polygon_opts,
        }
        self._popup_streams = []
        for e in elements:
            user_opts = user_opts_by_type.get(type(e))
            if user_opts is None or not self._should_include_popup(user_opts):
                continue
            source_df, segment_ends = self._source_df_for_element(e)
            if source_df.empty:
                continue
            callback = self._build_popup_callback(source_df, segment_ends)
            stream = hv.streams.Selection1D(source=e, popup=callback)
            e._gvw_popup_stream = stream
            self._popup_streams.append(stream)

    def _build_element_opts(
        self,
        geom_opts: tuple[dict, dict, dict],
        fast_lines: bool,
        category: str | None = None,
        colours: tuple[dict, str] | None = None,
    ) -> list:
        """Build the opts list passed to ``.opts()``.

        Internal defaults (``_GEOM_OPTS_DEFAULTS``, ``_OVERLAY_OPTS_DEFAULTS``) are
        merged first; user-supplied opts always win.

        Parameters
        ----------
        geom_opts:
            The caller's ``(point_opts, line_opts, polygon_opts)``, after
            ``_reconcile_tooltips_with_vdims``.
        fast_lines:
            Whether the lines take the fast route (``_uses_fast_lines``).
        category:
            When provided as a column-name string, a single global
            ``dim().categorize()`` expression is built from
            ``_build_global_category_palette`` and applied to all three
            geometry types: ``color`` for Points and Path, ``fill_color`` for
            Polygons. The palette is assigned sequentially — point categories
            first, then line, then polygon — so every category value gets a
            unique colour regardless of geometry type. A value that appears in
            multiple types always receives the same colour.
        colours:
            The answer of ``_category_colours``; needed with *category*.

        Returns
        -------
        list
            A list of four opts objects: Points, Path, Polygons, Overlay.

        Notes
        -----
        The category colour is built from the column *name*
        (``dim(category)``), because ``_element_vdims`` strips custom labels
        from the elements. It is injected for a geometry type only when the
        user's options for that type do not fully replace it:

        - Points: unless the user gave ``color``, or both ``line_color`` and
          ``fill_color``. One of the two alone overrides just that part and
          the other part keeps the category colour.
        - Lines: unless the user gave ``color`` or ``line_color``.
        - Polygons: unless the user gave ``fill_color``, or a ``color`` that
          counts as a colour (see ``_polygon_user_colours``: ``None``, an
          ``hv.Cycle`` and a column name do not replace the category colour).

        In both modes a user polygon ``color`` or ``fill_color`` is made to
        take effect by ``_polygon_colour_opts``.

        Lines on the fast route (``_uses_fast_lines``, review finding R-23)
        get no ``'hover'`` tool, no ``hover_tooltips`` and no category
        colour expression here. Their options carry ``_cut_lines_hook``
        instead, first among the hooks, whenever hover, the popup or the
        category colour applies to them; the category colour is set per
        element, as a fixed colour, in ``_build``.
        """
        tooltips = self._build_default_tooltips()
        point_opts, line_opts, polygon_opts = geom_opts

        def _geom_defaults(user_opts: dict, is_path: bool = False) -> dict:
            base = dict(self._GEOM_OPTS_DEFAULTS)
            include_hover = self._should_include_hover(user_opts)
            include_popup = self._should_include_popup(user_opts)
            if not include_hover or (is_path and fast_lines):
                base.pop("tools", None)
            if tooltips and include_hover and not (is_path and fast_lines):
                base["hover_tooltips"] = tooltips
            if include_popup:
                existing = list(base.get("tools", []))
                if "tap" not in existing:
                    existing.append("tap")
                base["tools"] = existing
                # Force per-segment CDS split on gv.Path when popup is enabled.
                # Bokeh splits a MultiLine glyph into one CDS row per segment
                # only when hover_tooltips, hover-in-tools, or a dim() colour
                # is present. Without that, Selection1D fires path-level
                # indices and the popup anchors to the whole line instead of
                # the tapped segment (visible mismatch with to_category_overlay()).
                #
                # The caller's own *empty* ``hover_tooltips`` does not stop
                # this (review finding R-26): it would leave no hover tool,
                # so the popup would be per line. It is honoured only when
                # the caller's ``tools`` hold a hover tool of their own,
                # which splits the data anyway and must not be stripped.
                if is_path and not include_hover and not fast_lines:
                    own_hover_tool = any(
                        isinstance(tool, HoverTool)
                        or tool in ("hover", "vline", "hline")
                        for tool in user_opts.get("tools") or []
                    )
                    if "hover_tooltips" not in user_opts or (
                        not user_opts["hover_tooltips"] and not own_hover_tool
                    ):
                        base["hover_tooltips"] = tooltips or [("", "")]
                        base["hooks"] = [self._strip_hover_tool_hook]
            return base

        rule = self._POPUP_BOX_STYLESHEET

        def _with_popup_rule(merged: dict, user_opts: dict) -> dict:
            # HoloViews applies ``backend_opts`` after the hooks have run,
            # so a caller's ``plot.stylesheets`` would replace the popup
            # rule. Add the rule to the caller's list (in the merged
            # options only; the caller's dict is left as it is).
            backend = user_opts.get("backend_opts")
            if not isinstance(backend, dict):
                return merged
            sheets = backend.get("plot.stylesheets")
            if not isinstance(sheets, (list, tuple)) or rule in sheets:
                return merged
            return {
                **merged,
                "backend_opts": {**backend, "plot.stylesheets": [*sheets, rule]},
            }

        def _with_hooks(
            merged: dict, defaults: dict, user_opts: dict, is_path: bool = False
        ) -> dict:
            # Hooks are combined, never overwritten: the internal hook for
            # lines (the hook that cuts the lines into segments on the fast
            # route, or the strip-hover hook on the slow one), then the
            # caller's hooks, which therefore see the cut data, then the
            # hook that keeps the popup's close button visible (R-09), which
            # runs last so that it sees the stylesheets the caller's hooks
            # leave.
            #
            # A ``hooks`` value that is not a list or tuple is passed on as
            # given, so that HoloViews reports it. Where nothing internal is
            # added, the caller's value is also passed on as given, except
            # for lines, whose hooks have always been rebuilt as a list.
            has_popup = self._should_include_popup(user_opts)
            if has_popup:
                merged = _with_popup_rule(merged, user_opts)
            user_hooks = user_opts.get("hooks", [])
            if not isinstance(user_hooks, (list, tuple)):
                return merged
            internal = list(defaults.get("hooks", []))
            if not internal and not has_popup and not is_path:
                return merged
            hooks = internal + list(user_hooks)
            if has_popup:
                hooks.append(self._popup_stylesheet_hook)
            merged = {k: v for k, v in merged.items() if k != "hooks"}
            if hooks:
                merged["hooks"] = hooks
            return merged

        point_defaults = _geom_defaults(point_opts)
        polygon_defaults = _geom_defaults(polygon_opts)

        point_color: dict = {}
        line_color: dict = {}
        poly_fill: dict = {}
        legend_opts: dict = {}
        line_category_colour = False
        if category is not None:
            col = category
            mapping, default_color = colours
            dim_expr = dim(col).categorize(categories=mapping, default=default_color)
            point_replaced = "color" in point_opts or (
                "line_color" in point_opts and "fill_color" in point_opts
            )
            if not point_replaced:
                point_color = {"color": dim_expr}
            line_category_colour = self._lines_take_category_colour(line_opts)
            # On the fast route each line element gets its category's
            # colour as a fixed value in ``_build`` instead: a colour
            # expression would make HoloViews split the data itself.
            if line_category_colour and not fast_lines:
                line_color = {"color": dim_expr}
            # A ``fill_color`` key of any kind keeps the category fill out, as
            # it always has; a ``color`` does so only when it can be drawn.
            polygon_has_color, _ = self._polygon_user_colours(polygon_opts)
            if not polygon_has_color and "fill_color" not in polygon_opts:
                poly_fill = {"fill_color": dim_expr}
            legend_opts = {"show_legend": True}
        else:
            default_cycle = {"color": hv.Cycle(values=self._DEFAULT_PALETTE)}
            point_color = default_cycle
            line_color = default_cycle

        path_defaults = _geom_defaults(line_opts, is_path=True)
        # Where the per-segment split was forced, the caller's empty
        # ``hover_tooltips`` must not replace the forced one (R-26).
        line_user = line_opts
        if self._strip_hover_tool_hook in path_defaults.get("hooks", []):
            line_user = {k: v for k, v in line_opts.items() if k != "hover_tooltips"}
        if fast_lines:
            line_hover = self._should_include_hover(line_opts)
            line_popup = self._should_include_popup(line_opts)
            # The lines are cut whenever HoloViews would have split them:
            # for hover, for the popup, and for the category colour.
            if line_hover or line_popup or line_category_colour:
                hover_pairs = None
                if line_hover:
                    hover_pairs = list(line_opts.get("hover_tooltips") or tooltips)
                cut_options = {
                    "tooltips": hover_pairs,
                    "columns": line_hover or line_popup,
                }
                if line_popup and not line_hover:
                    cut_options["hidden"] = tooltips or [("", "")]
                path_defaults["hooks"] = [
                    functools.partial(GVPlot._cut_lines_hook, **cut_options)
                ]
                # With the popup on and hover off for lines, the slow
                # route's strip-hover hook removes every hover tool on the
                # figure, those of other elements included. It is kept
                # here so that the fast route leaves the same tools.
                if line_popup and not line_hover:
                    path_defaults["hooks"].append(self._strip_hover_tool_hook)
                # No hover option may reach HoloViews, or it would make
                # the hover tool and the per-segment data itself.
                line_user = {
                    k: v for k, v in line_opts.items() if k != "hover_tooltips"
                }
                if isinstance(line_user.get("tools"), list):
                    line_user["tools"] = [t for t in line_user["tools"] if t != "hover"]
        any_popup = any(
            self._should_include_popup(user_opts)
            for user_opts in (point_opts, line_opts, polygon_opts)
        )
        overlay_merged = {**self._OVERLAY_OPTS_DEFAULTS, **self.overlay_opts}
        if any_popup:
            overlay_merged = _with_popup_rule(overlay_merged, self.overlay_opts)
            overlay_hooks = self.overlay_opts.get("hooks", [])
            if isinstance(overlay_hooks, (list, tuple)):
                overlay_merged["hooks"] = [
                    *overlay_hooks,
                    self._popup_stylesheet_hook,
                ]

        path_merged = _with_hooks(
            {**path_defaults, **legend_opts, **line_color, **line_user},
            path_defaults,
            line_opts,
            is_path=True,
        )
        # While the line hooks run, the hover tool of fast-route lines is
        # in ``plot.handles["hover"]`` for the caller's hooks to find. A
        # hook after the caller's takes it out again
        # (``_lend_hover_handle``); the popup's stylesheet hook stays last.
        line_hooks = path_merged.get("hooks")
        if isinstance(line_hooks, list) and any(
            self._is_cut_hook(hook)
            and (hook.keywords.get("tooltips") or hook.keywords.get("hidden"))
            for hook in line_hooks
        ):
            tail = []
            if line_hooks[-1] == self._popup_stylesheet_hook:
                tail = [line_hooks[-1]]
                line_hooks = line_hooks[:-1]
            path_merged["hooks"] = [
                *line_hooks,
                self._release_hover_handle_hook,
                *tail,
            ]

        return [
            opts.Points(
                **_with_hooks(
                    {**point_defaults, **legend_opts, **point_color, **point_opts},
                    point_defaults,
                    point_opts,
                )
            ),
            opts.Path(**path_merged),
            opts.Polygons(
                **_with_hooks(
                    {
                        **polygon_defaults,
                        **legend_opts,
                        **poly_fill,
                        **polygon_opts,
                        **self._polygon_colour_opts(polygon_opts),
                    },
                    polygon_defaults,
                    polygon_opts,
                )
            ),
            opts.Overlay(**overlay_merged),
        ]

    def _build(
        self, category: str | bool | None = None, *, require_category: bool = False
    ) -> tuple[list, list]:
        """Build styled elements: the one routine behind the public build methods.

        Resolves the category once, checks it against ``vdims``, prepares
        the frame (``_prepared_frame``: column names, rows that cannot be
        drawn, coordinate system, undrawable values), splits it into
        points, lines and polygons once (``_geometry_subsets``), builds the
        elements, builds and applies the options, and attaches the popup
        streams. Nothing is drawn. The ``popup`` and ``hover`` parameters
        and ``geodataframe`` are never changed.

        Parameters
        ----------
        category:
            Falsy (``None``, ``False`` or ``""``) builds one element per
            geometry type. ``True`` uses the active category column and a
            string names a column, as in ``to_category_overlay()``.
        require_category:
            When ``True`` the category is resolved even if *category* is
            falsy, so a falsy value raises the same error as it does in
            ``to_category_overlay()``.

        Returns
        -------
        tuple[list, list]
            ``(elements, element_opts)``: the WMTS tile element followed by
            the styled geometry elements, and the four opts objects from
            ``_build_element_opts`` (the last is for the overlay).

        Raises
        ------
        TypeError, ValueError
            As raised by ``_resolve_category``,
            ``_assert_category_in_vdims`` and ``_check_column_names``.
        """
        col = None
        values = None
        if category or require_category:
            col, values = self._resolve_category(category)
            self._assert_category_in_vdims(col)
        frame = self._prepared_frame()
        if values and frame[col].dtype != self.geodataframe[col].dtype:
            # The categories were durations or intervals and are text now
            # (``_text_for_undrawable_values``), so their values must be too.
            values = [str(value) for value in values]
        subsets = None if frame is None else self._geometry_subsets(frame)
        elements = self._build_overlay_elements(
            category=col, categories=values, subsets=subsets
        )
        # Worked out once here and passed on. The three calls are made
        # directly from this method so that the warning they may give names
        # the line that called the public build method.
        point_opts = self._reconcile_tooltips_with_vdims(self.point_opts)
        line_opts = self._reconcile_tooltips_with_vdims(self.line_opts)
        polygon_opts = self._reconcile_tooltips_with_vdims(self.polygon_opts)
        fast_lines = self._uses_fast_lines(line_opts)
        colours = None if col is None else self._category_colours(col, subsets)
        element_opts = self._build_element_opts(
            (point_opts, line_opts, polygon_opts), fast_lines, col, colours
        )
        opts_map = {
            gv.Points: element_opts[0],
            gv.Path: element_opts[1],
            gv.Polygons: element_opts[2],
        }
        elements = [
            e.opts(opts_map[type(e)]) if type(e) in opts_map else e for e in elements
        ]
        if (
            col is not None
            and fast_lines
            and self._lines_take_category_colour(line_opts)
        ):
            # Fast route (R-23): each line element holds one category
            # value, so it takes that value's colour as a fixed colour.
            mapping, default_color = colours
            elements = [
                e.opts(color=self._category_colour_of(e, col, mapping, default_color))
                if type(e) is gv.Path
                else e
                for e in elements
            ]
        if self.popup:
            self._attach_popup_streams(elements)
        return elements, element_opts

    def to_overlay(self) -> gv.Overlay:
        """Build and return a ``gv.Overlay`` with a WMTS basemap and all geometry types.

        Elements are built from the geometry subsets of ``geodataframe``. Styling from
        ``point_opts``, ``line_opts``, ``polygon_opts``, and ``overlay_opts``
        is applied to the returned overlay. ``group`` and ``label`` are forwarded
        directly to each GeoViews element, following the standard HoloViews API
        convention.

        Returns
        -------
        gv.Overlay
            Overlay containing a WMTS tile layer and any non-empty geometry
            elements, with opts applied.
        """
        elements, element_opts = self._build()
        plot = gv.Overlay(elements)
        plot.opts(element_opts)
        return plot

    def to_category_overlay(self, category: str | bool = True) -> gv.Overlay:
        """Build and return a ``gv.Overlay`` split by category values.

        Each unique value in the resolved category column produces one GeoViews
        element per geometry type, with ``label=str(value)``; GeoViews/Bokeh
        uses these labels to create a legend entry per category. ``self.label``
        is not used — the category values drive element labelling. ``self.group``
        is forwarded unchanged to all elements. Rows whose category value is
        missing are drawn as one more element per geometry type, labelled
        ``(missing)``, in the next palette colour; these elements come last,
        so ``(missing)`` is the last legend entry.

        Parameters
        ----------
        category:
            ``True`` (default) uses the active category column (``self.category``),
            which is the first ``dtype='category'`` column or the first
            low-cardinality object column (≤ 20 unique values), columns with
            no values at all being skipped. A string names
            an explicit column to use; the column must meet the same criteria.

        Returns
        -------
        gv.Overlay
            Overlay containing a WMTS tile layer and one element per category
            value (per geometry type), with opts applied.

        Raises
        ------
        ValueError
            If ``geodataframe`` is ``None``, no qualifying category column exists (when
            ``category=True``), the named column does not qualify, or the resolved
            category column is not declared in an explicitly-set ``vdims``.
        """
        elements, element_opts = self._build(category, require_category=True)
        plot = gv.Overlay(elements)
        plot.opts(element_opts)
        return plot

    def to_elements(
        self, category: str | bool | None = None, *, include_wmts: bool = True
    ) -> list:
        """Return the raw list of GeoViews elements, not wrapped in a ``gv.Overlay``.

        Parameters
        ----------
        category:
            Same semantics as ``to_category_overlay()``. ``None`` or ``False``
            returns non-categorical elements; ``True`` uses the default category
            column; a string column name uses that column.
        include_wmts : bool, optional
            Whether to include the WMTS tile layer in the returned list.
            Defaults to ``True``. Pass ``False`` to omit the tile layer, e.g.
            when composing elements into a custom overlay that supplies its own
            basemap.

        Returns
        -------
        list
            Raw GeoViews element list. When ``include_wmts=True`` (default) the
            WMTS tile layer is the first item, followed by any non-empty geometry
            elements.

        Raises
        ------
        TypeError
            If *category* names an ``object`` column holding non-string values.
        ValueError
            If *category* is truthy and ``geodataframe`` is ``None``, no
            qualifying category column exists (when ``category=True``), the
            named column does not qualify, or the resolved category column is
            not declared in an explicitly-set ``vdims`` (the same checks as
            ``to_category_overlay()``).

        Notes
        -----
        When ``category`` is truthy, label behaviour follows
        ``to_category_overlay()``: ``self.label`` is ignored and each element
        receives ``str(category_value)`` as its label. When ``category`` is
        falsy, ``self.label`` is forwarded directly.
        """
        elements, _ = self._build(category)
        if not include_wmts:
            elements = [e for e in elements if not isinstance(e, gv.WMTS)]
        return elements

    def reset(self, keep_geodataframe: bool = True) -> None:
        """Reset this instance to its post-instantiation state.

        Parameters
        ----------
        keep_geodataframe : bool, optional
            When ``True`` (default) the assigned ``geodataframe`` is preserved and all
            other parameters are returned to their defaults — equivalent to
            constructing a fresh ``GVPlot(geodataframe=self.geodataframe)``.
            When ``False`` every parameter including ``geodataframe`` is reset to its
            default, equivalent to a freshly instantiated ``GVPlot()``.
        """
        saved_geodataframe = self.geodataframe if keep_geodataframe else None
        for name, p in self.param.objects().items():
            if name == "name":
                continue
            setattr(self, name, copy.deepcopy(p.default))
        if keep_geodataframe:
            self.geodataframe = saved_geodataframe
        self._category = None
