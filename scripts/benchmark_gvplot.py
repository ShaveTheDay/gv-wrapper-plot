"""Time ``GVPlot`` builds and line drawing on synthetic data.

Builds its data in memory (nothing is read or written), times the public
build methods with the popup and hover switched on and off, times how long
HoloViews takes to draw the line cases, and prints one table.

Run from the project root::

    uv run python scripts/benchmark_gvplot.py

Three frames are used:

- a mixed frame (default 30,000 points, 15,000 lines, 5,000 polygons);
- the same mixed frame in Web Mercator (EPSG:3857), which every build has
  to convert to longitude/latitude first (review finding R-11); it is built
  but not drawn;
- a lines-only frame (default 2,000 lines), which is also drawn.

Each line has five vertices (four segments) by default. Every frame has a
unique ``name`` column, a ten-value string column ``kind`` and an integer
column ``val``.

Options::

    --points N --lines N --polygons N   size of the mixed frame
    --small-lines N                     size of the lines-only frame
    --vertices N                        vertices per line
    --popup-max-lines N                 skip popup-on builds of a frame with
                                        more lines than this (0 = no limit)
    --render-max-lines N                skip drawing a frame with more lines
                                        than this (0 = no limit)
    --repeat N                          run each case N times, keep the best

Drawing lines with hover or the popup on costs HoloViews several
milliseconds per line (review finding R-23), so the drawing cases are
limited to 2,000 lines unless ``--render-max-lines`` says otherwise.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Callable
from pathlib import Path

import bokeh
import geopandas as gpd
import geoviews as gv
import holoviews as hv
import numpy as np
import pandas as pd
import panel as pn
import shapely

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gvplot import GVPlot  # noqa: E402

logger = logging.getLogger("benchmark_gvplot")

N_KINDS = 10
SKIPPED = "skipped"


def make_frame(
    n_points: int, n_lines: int, n_polygons: int, vertices: int = 5, seed: int = 0
) -> gpd.GeoDataFrame:
    """Return a synthetic frame of points, then lines, then polygons.

    Parameters
    ----------
    n_points, n_lines, n_polygons : int
        Number of features of each geometry type.
    vertices : int
        Vertices per line (at least 2).
    seed : int
        Seed for the random positions, so runs can be compared.

    Returns
    -------
    geopandas.GeoDataFrame
        Columns ``name`` (unique strings), ``kind`` (``N_KINDS`` string
        values in rotation), ``val`` (integers) and the geometry, in
        EPSG:4326.
    """
    rng = np.random.default_rng(seed)
    total = n_points + n_lines + n_polygons
    lon = rng.uniform(-170.0, 170.0, total)
    lat = rng.uniform(-60.0, 60.0, total)

    geoms: list[np.ndarray] = []
    if n_points:
        geoms.append(shapely.points(lon[:n_points], lat[:n_points]))
    if n_lines:
        start = slice(n_points, n_points + n_lines)
        steps = np.arange(vertices) * 0.01
        coords = np.empty((n_lines, vertices, 2))
        coords[:, :, 0] = lon[start, None] + steps
        coords[:, :, 1] = lat[start, None] + steps * (np.arange(vertices) % 2)
        geoms.append(shapely.linestrings(coords))
    if n_polygons:
        start = slice(n_points + n_lines, total)
        dx = np.array([0.0, 0.01, 0.01, 0.0, 0.0])
        dy = np.array([0.0, 0.0, 0.01, 0.01, 0.0])
        rings = np.empty((n_polygons, 5, 2))
        rings[:, :, 0] = lon[start, None] + dx
        rings[:, :, 1] = lat[start, None] + dy
        geoms.append(shapely.polygons(shapely.linearrings(rings)))

    index = np.arange(total)
    return gpd.GeoDataFrame(
        {
            "name": [f"f{i}" for i in index],
            "kind": [f"k{i % N_KINDS}" for i in index],
            "val": index,
        },
        geometry=np.concatenate(geoms) if geoms else [],
        crs="EPSG:4326",
    )


def best_time(func: Callable[[], object], repeat: int) -> float:
    """Return the shortest of *repeat* timings of ``func()``, in seconds."""
    best = float("inf")
    for _ in range(repeat):
        start = time.perf_counter()
        func()
        best = min(best, time.perf_counter() - start)
    return best


def build_cases(
    frame_name: str,
    gdf: gpd.GeoDataFrame,
    n_lines: int,
    popup_max_lines: int,
    repeat: int,
) -> list[tuple[str, str, str]]:
    """Time the two overlay builds for every popup and hover setting.

    Parameters
    ----------
    frame_name : str
        Label of the frame, for the table.
    gdf : geopandas.GeoDataFrame
        The data to build from.
    n_lines : int
        Number of lines in *gdf*.
    popup_max_lines : int
        Popup-on cases are skipped when *n_lines* is greater (0 = no limit).
    repeat : int
        Timings per case; the best is kept.

    Returns
    -------
    list[tuple[str, str, str]]
        ``(frame, case, seconds or "skipped")`` rows.
    """
    rows = []
    for popup in (False, True):
        for hover in (True, False):
            for method in ("to_overlay", "to_category_overlay"):
                case = (
                    f"build {method}(), popup {'on' if popup else 'off'}, "
                    f"hover {'on' if hover else 'off'}"
                )
                if popup and popup_max_lines and n_lines > popup_max_lines:
                    rows.append((frame_name, case, SKIPPED))
                    continue
                plot = GVPlot(geodataframe=gdf, popup=popup, hover=hover)
                if method == "to_overlay":
                    func = plot.to_overlay
                else:

                    def func(plot: GVPlot = plot) -> object:
                        return plot.to_category_overlay("kind")

                rows.append((frame_name, case, f"{best_time(func, repeat):.2f}"))
                logger.info("  done: %s | %s", frame_name, case)
    return rows


def render_cases(
    frame_name: str,
    gdf: gpd.GeoDataFrame,
    n_lines: int,
    render_max_lines: int,
    repeat: int,
) -> list[tuple[str, str, str]]:
    """Time how long HoloViews takes to draw the overlay of a frame.

    The ``to_overlay()`` result is drawn with hover and popup off, with
    each of them on alone, and with both on; the ``to_category_overlay()``
    result (by the ``kind`` column) with both off and both on. Whenever
    hover or the popup is on, the drawn line data has one row per segment.

    Parameters
    ----------
    frame_name : str
        Label of the frame, for the table.
    gdf : geopandas.GeoDataFrame
        The data to draw.
    n_lines : int
        Number of lines in *gdf*.
    render_max_lines : int
        All cases are skipped when *n_lines* is greater (0 = no limit).
    repeat : int
        Timings per case; the best is kept.

    Returns
    -------
    list[tuple[str, str, str]]
        ``(frame, case, seconds or "skipped")`` rows.
    """
    rows = []
    settings = (
        ("to_overlay", "hover off, popup off", False, False),
        ("to_overlay", "hover on, popup off", True, False),
        ("to_overlay", "hover off, popup on", False, True),
        ("to_overlay", "hover on, popup on", True, True),
        ("to_category_overlay", "hover off, popup off", False, False),
        ("to_category_overlay", "hover on, popup on", True, True),
    )
    for method, label, hover, popup in settings:
        case = f"draw {method}() result, {label}"
        if render_max_lines and n_lines > render_max_lines:
            rows.append((frame_name, case, SKIPPED))
            continue
        plot = GVPlot(geodataframe=gdf, popup=popup, hover=hover)
        if method == "to_overlay":
            overlay = plot.to_overlay()
        else:
            overlay = plot.to_category_overlay("kind")

        def func(overlay: gv.Overlay = overlay) -> object:
            return hv.render(overlay)

        rows.append((frame_name, case, f"{best_time(func, repeat):.2f}"))
        logger.info("  done: %s | %s", frame_name, case)
    return rows


def format_table(rows: list[tuple[str, str, str]]) -> str:
    """Return the result rows as a Markdown table."""
    head = ("Frame", "Case", "Seconds")
    widths = [max(len(r[i]) for r in [head, *rows]) for i in range(3)]
    lines = [
        "| " + " | ".join(h.ljust(w) for h, w in zip(head, widths)) + " |",
        "|" + "|".join("-" * (w + 2) for w in widths) + "|",
    ]
    lines += [
        "| " + " | ".join(c.ljust(w) for c, w in zip(row, widths)) + " |"
        for row in rows
    ]
    return "\n".join(lines)


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse the command-line options (see the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--points", type=int, default=30_000)
    parser.add_argument("--lines", type=int, default=15_000)
    parser.add_argument("--polygons", type=int, default=5_000)
    parser.add_argument("--small-lines", type=int, default=2_000)
    parser.add_argument("--vertices", type=int, default=5)
    parser.add_argument("--popup-max-lines", type=int, default=0)
    parser.add_argument("--render-max-lines", type=int, default=2_000)
    parser.add_argument("--repeat", type=int, default=1)
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    """Run the benchmark and log the table; return the process exit status."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args(argv)
    logger.info(
        "python %s, geoviews %s, holoviews %s, bokeh %s, panel %s, "
        "geopandas %s, pandas %s, shapely %s",
        sys.version.split()[0],
        gv.__version__,
        hv.__version__,
        bokeh.__version__,
        pn.__version__,
        gpd.__version__,
        pd.__version__,
        shapely.__version__,
    )

    total = args.points + args.lines + args.polygons
    mixed_name = (
        f"mixed {total:,} ({args.points:,} points, {args.lines:,} lines, "
        f"{args.polygons:,} polygons)"
    )
    lines_name = f"lines only {args.small_lines:,}"
    mixed = make_frame(args.points, args.lines, args.polygons, args.vertices)
    lines_only = make_frame(0, args.small_lines, 0, args.vertices)

    rows = []
    rows += build_cases(
        mixed_name, mixed, args.lines, args.popup_max_lines, args.repeat
    )
    rows += render_cases(
        mixed_name, mixed, args.lines, args.render_max_lines, args.repeat
    )
    rows += build_cases(
        f"mixed {total:,} in EPSG:3857 (converted at each build)",
        mixed.to_crs("EPSG:3857"),
        args.lines,
        args.popup_max_lines,
        args.repeat,
    )
    rows += build_cases(
        lines_name, lines_only, args.small_lines, args.popup_max_lines, args.repeat
    )
    rows += render_cases(
        lines_name, lines_only, args.small_lines, args.render_max_lines, args.repeat
    )
    logger.info("\n%s", format_table(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
