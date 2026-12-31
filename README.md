# gv-wrapper-plot

`GVPlot` is a small wrapper around [GeoViews](https://geoviews.org/) that turns
a GeoDataFrame into an interactive map. It draws points, lines and polygons on
a tile basemap, optionally split by a category column, with hover tooltips and
tap popups.

Co-authored with Anthropic's Claude.

## Requirements

- Python 3.11 or newer
- GeoViews 1.14.1 or newer
- HoloViews 1.19.1 or newer

The full list of dependencies is in `pyproject.toml`.

## Setup

With [uv](https://docs.astral.sh/uv/), from the project folder:

```bash
uv sync
```

`GVPlot` is one file, `src/gvplot.py`. To use it in another project, copy that
file there and install the dependencies listed in `pyproject.toml`.

## Quick start

Save this as `example.py` in the project folder:

```python
import sys

sys.path.insert(0, "src")

import geopandas as gpd
import geoviews as gv
from shapely.geometry import LineString, Point, Polygon

from gvplot import GVPlot

gdf = gpd.GeoDataFrame(
    {
        "name": ["Lookout", "Trail", "Reserve"],
        "kind": ["place", "route", "area"],
    },
    geometry=[
        Point(149.10, -35.28),
        LineString([(149.05, -35.32), (149.12, -35.30), (149.16, -35.25)]),
        Polygon([(149.00, -35.30), (149.06, -35.30), (149.03, -35.24)]),
    ],
    crs="EPSG:4326",
)

plot = GVPlot(geodataframe=gdf, overlay_opts={"width": 700, "height": 500})
gv.save(plot.to_category_overlay("kind"), "example.html")
```

Run it with `uv run python example.py`, then open `example.html` in a browser.
In a notebook, make `plot.to_overlay()` the last line of a cell instead.

## Building plots

| Method | Returns |
|---|---|
| `to_overlay()` | One overlay: the basemap and all geometries |
| `to_category_overlay(category=True)` | An overlay split by a category column, with a legend. Give a column name, or leave it out to use the first suitable column |
| `to_elements()` | A list of the GeoViews elements, for building your own overlay |
| `reset()` | Nothing. Returns the options to their defaults |

A category column has the pandas `category` type, or holds text with at most 20
different values. A column with no values is never picked automatically, but you
can still name it.

To group numbers into ranges, use `pd.cut`. The legend has one entry per range,
in order:

```python
gdf["band"] = pd.cut(gdf["val"], [0, 10, 20, 30])
plot = GVPlot(geodataframe=gdf)
plot.to_category_overlay("band")  # (0, 10], (10, 20], (20, 30]
```

The main options are `hover`, `popup`, `kdims`, `vdims`, `tile_url`,
`point_opts`, `line_opts`, `polygon_opts` and `overlay_opts`. The four `_opts`
dictionaries are passed on to GeoViews and HoloViews. The docstrings in
`src/gvplot.py` describe every option.

## Choosing what tooltips show

Tooltips and popups show every column unless you set `vdims`:

| Setting | Tooltips and popups show |
|---|---|
| `vdims=None` (the default) | Every column, except the geometry, `Shape_Length` and `Shape_Area` |
| `vdims=["name", ("val", "Value")]` | Only these columns; `val` is labelled "Value" |
| `vdims=[]` | Nothing: no tooltips and no popups |

With `vdims=[]`, hover stays only where you ask for it: `"hover"` or a hover
tool in a `tools` list, or tooltips that name no column, such as `$x`.

You can write your own tooltips with `hover_tooltips` in `point_opts`,
`line_opts` or `polygon_opts`:

```python
plot = GVPlot(
    geodataframe=gdf,
    vdims=["name", "val"],
    point_opts={"hover_tooltips": [("Value", "@{val}{0.0}")]},
)
```

If `vdims` is set, your tooltips are kept when every column they name with `@`
is in `vdims`. They can use some of the columns, any order, number formats or
HTML. If they name any other column, a warning lists it, and the tooltips are
replaced by ones made from `vdims` (or removed for `vdims=[]`).

## Popups

`GVPlot(geodataframe=gdf, popup=True)` opens a popup when a feature is tapped.
A popup needs a running Python process, so it works under `panel serve` and in
a notebook, but not in a saved HTML file.

In VS Code a plot with `popup=True` is shown as a Jupyter widget, which needs
the `jupyter_bokeh` and `ipywidgets` packages in the notebook's environment.

**Known issue:** with some dark Panel templates the popup's close button ("x")
is hard to see. It still works when clicked. With `pn.extension(theme="dark")`
and no template it is visible.

## What data is accepted

- **Coordinate systems.** Any coordinate system is converted to
  longitude/latitude (EPSG:4326) in a copy; your frame is not changed. A frame
  with no coordinate system is read as longitude/latitude, with a warning if
  its coordinates cannot be degrees.
- **Rows that cannot be drawn** are left out, with one warning that gives the
  counts: missing or empty geometries, geometry types other than points, lines
  and polygons, and lines or polygons wholly beyond about 85 degrees north or
  south.
- **Missing category values** are drawn under a last legend entry, `(missing)`.
- **Durations and intervals** are shown as text in tooltips and popups, for
  example `0 days 00:01:30` and `(0, 10]`.
- **Lists, dicts, decimals and other objects** in a column are also shown as
  text.
- **Columns called `Longitude` or `Latitude`** are ordinary attribute columns.
  Positions always come from the geometry.
- **Column names** must be non-empty text, all different, and not equal to a
  name given in `kdims`. Otherwise a `ValueError` names the column.

## Notes on lines

With hover or popups on, tooltips and popups belong to the line segment under
the pointer. `GVPlot` prepares those segments itself, which is much faster than
the standard HoloViews route for large numbers of lines.

This work is done by a hook on each line element, so **do not replace the hooks
of a line element after `GVPlot` returns it**. Give your own hooks in
`line_opts`, or add to the existing list:

```python
element = element.opts(hooks=[*element.opts.get().kwargs["hooks"], my_hook])
```
Each entry of a line's `xs` and `ys` is a plain list `[x0, x1]`, not a NumPy
array. A hook that does arithmetic on an entry needs `np.asarray(...)` around it.

Some settings in `line_opts` use the slower route, such as your own `HoverTool`
object, a colour or line style taken from the data, or tooltips with a number
format or HTML. Plain tooltips such as `[("Name", "@{name}")]` stay fast.

## Two maps on one page

Panel links the axes of maps shown on one page. Two linked maps of different
sizes can make the page zoom out without end. To prevent it, do any one of
these:

- give the maps the same `width` and `height`;
- pass `overlay_opts={"shared_axes": False}` to at least one of them;
- show at least one with `pn.pane.HoloViews(plot, linked_axes=False)`.

## Benchmark

```bash
uv run python scripts/benchmark_gvplot.py
```

This times building and drawing on made-up data and prints a table. It reads
and writes no files. Add `--help` to see the size options.

## Licence

MIT. See `LICENSE`.
