# -*- coding: utf-8 -*-
"""
Created on Wed Nov 25 14:40:29 2026

@author: WangX3
"""

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Plot and export source locations relevant to a nested D-Flow FM mesh.

Relevant means that the designated source endpoint lies in or on a mesh face.
For every relevant PLI block, all original vertices are transformed to RD New
and written below ``Nested_sourceandsinks``. Original files are not changed.
"""

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.io.img_tiles as cimgt
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from cartopy.mpl.gridliner import LATITUDE_FORMATTER, LONGITUDE_FORMATTER
from matplotlib.collections import PolyCollection
from pyproj import Transformer
from shapely.geometry import Point, Polygon
from shapely.strtree import STRtree


# =============================================================================
# USER SETTINGS
# =============================================================================

FLOW_GRID_FILE = Path("Nested_grid/Full_net_bedlevel.nc")
SOURCE_SINK_DIR = Path("DCSM_files/Source_sinks")
OUTPUT_SOURCE_DIR = Path("Nested_sourceandsinks")

# Set to None to determine the map extent from the flow grid and source points.
# Manual form: [longitude_min, longitude_max, latitude_min, latitude_max]
EXTENT = None
EXTENT_PADDING_DEGREES = 0.12

ZOOM = 8
LABEL_SOURCE_POINTS = True
SOURCE_MARKER_SIZE = 42
FLOW_FACE_COLOR = "#E8A500"
FLOW_EDGE_COLOR = "#FFB000"

# D-Flow FM convention: in a multi-point source/sink PLI, the final point is
# the source (TO) point and the first point is the sink (FROM) point. Set this
# to False only if every PLI vertex should be displayed.
SOURCE_END_ONLY = True

# Numerical tolerance for a source endpoint lying immediately beside a mesh
# edge. This does not relocate an outside source.
MESH_EDGE_TOLERANCE_M = 0.10


# =============================================================================
# INPUT READERS
# =============================================================================

def find_variable(dataset, candidates, description):
    """Return the first available variable name from a candidate list."""
    for name in candidates:
        if name in dataset.variables:
            return name
    raise KeyError(
        "Could not find {}. Tried: {}\nAvailable variables:\n{}".format(
            description, candidates, list(dataset.variables)
        )
    )


def read_flow_grid(ncfile):
    """Read node coordinates and face-node connectivity from a UGRID net file."""
    with xr.open_dataset(ncfile) as dataset:
        x_name = find_variable(
            dataset,
            ["mesh2d_node_x", "Mesh2_node_x", "NetNode_x", "lon"],
            "flow-grid node x-coordinate",
        )
        y_name = find_variable(
            dataset,
            ["mesh2d_node_y", "Mesh2_node_y", "NetNode_y", "lat"],
            "flow-grid node y-coordinate",
        )
        face_name = find_variable(
            dataset,
            [
                "mesh2d_face_nodes",
                "Mesh2_face_nodes",
                "NetElemNode",
                "mesh2d_face_node_connectivity",
                "face_nodes",
            ],
            "face-node connectivity",
        )

        x = np.asarray(dataset[x_name].values, dtype=float).squeeze()
        y = np.asarray(dataset[y_name].values, dtype=float).squeeze()
        faces = np.asarray(dataset[face_name].values, dtype=float)
        start_index = dataset[face_name].attrs.get("start_index")

    if x.ndim != 1 or y.ndim != 1 or x.size != y.size:
        raise ValueError("Unexpected node-coordinate shapes: {} and {}".format(
            x.shape, y.shape
        ))

    if faces.ndim != 2:
        raise ValueError("Face connectivity must be two-dimensional: {}".format(
            faces.shape
        ))
    if faces.shape[0] <= 8 < faces.shape[1]:
        faces = faces.T

    faces[~np.isfinite(faces)] = np.nan
    faces[faces > 1e20] = np.nan
    valid = faces[np.isfinite(faces)]
    if start_index is not None:
        faces -= int(start_index)
    elif valid.size and np.nanmin(valid) == 1:
        faces -= 1

    return x, y, faces


def read_pli_blocks(filename):
    """Read named coordinate blocks from a standard or simple PLI file.

    Standard PLI structure::

        polyline_name
        number_of_points  number_of_columns
        x  y  [z/name/...]

    As a fallback, every valid ``x y [name]`` line is treated as an individual
    source record.
    """
    with open(filename, "r", encoding="utf-8-sig") as stream:
        lines = [
            line.strip()
            for line in stream
            if line.strip() and not line.lstrip().startswith(("#", "*"))
        ]

    blocks = []
    index = 0
    while index + 1 < len(lines):
        block_name = lines[index].strip()
        dimensions = lines[index + 1].split()
        try:
            point_count = int(dimensions[0])
            column_count = int(dimensions[1])
        except (ValueError, IndexError):
            index += 1
            continue

        first_record = index + 2
        final_record = first_record + point_count
        if point_count < 1 or column_count < 2 or final_record > len(lines):
            index += 1
            continue

        coordinates = []
        valid_block = True
        for line in lines[first_record:final_record]:
            fields = line.split()
            try:
                coordinates.append((float(fields[0]), float(fields[1])))
            except (ValueError, IndexError):
                valid_block = False
                break

        if valid_block:
            blocks.append((block_name, np.asarray(coordinates, dtype=float)))
            index = final_record
        else:
            index += 1

    if blocks:
        return blocks

    # Fallback for files containing plain x, y and optional name columns.
    for record_number, line in enumerate(lines, start=1):
        fields = line.split()
        try:
            x_coordinate = float(fields[0])
            y_coordinate = float(fields[1])
        except (ValueError, IndexError):
            continue

        # Avoid interpreting a small PLI dimension line such as "2 3" as a
        # geographic coordinate.
        if abs(x_coordinate) <= 1000 and abs(y_coordinate) <= 1000:
            continue

        point_name = " ".join(fields[2:]).strip()
        if not point_name:
            point_name = "point_{:02d}".format(record_number)
        blocks.append(
            (point_name, np.asarray([[x_coordinate, y_coordinate]], dtype=float))
        )

    if not blocks:
        raise ValueError("No valid coordinates found in {}".format(filename))
    return blocks


def collect_source_points(directory):
    """Collect source endpoints from every PLI file below *directory*."""
    if not directory.is_dir():
        raise FileNotFoundError("Source/sink directory not found: {}".format(directory))

    pli_files = sorted(
        path for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() == ".pli"
    )
    if not pli_files:
        raise FileNotFoundError("No .pli files found in {}".format(directory))

    records = []
    for pli_file in pli_files:
        blocks = read_pli_blocks(pli_file)
        relative_name = str(pli_file.relative_to(directory))
        for block_name, coordinates in blocks:
            selected = coordinates[-1:] if SOURCE_END_ONLY else coordinates
            for point_number, (x_coordinate, y_coordinate) in enumerate(selected, start=1):
                if len(selected) == 1:
                    label = pli_file.stem
                    if len(blocks) > 1:
                        label = "{}: {}".format(pli_file.stem, block_name)
                else:
                    label = "{}: {}-{}".format(
                        pli_file.stem, block_name, point_number
                    )
                records.append(
                    {
                        "label": label,
                        "block": block_name,
                        "file": relative_name,
                        "source_path": pli_file,
                        "coordinates": coordinates.copy(),
                        "x": float(x_coordinate),
                        "y": float(y_coordinate),
                    }
                )
    return records


# =============================================================================
# COORDINATES AND PLOTTING
# =============================================================================

RD_TO_WGS84 = Transformer.from_crs(
    "EPSG:28992", "EPSG:4326", always_xy=True
)
WGS84_TO_RD = Transformer.from_crs(
    "EPSG:4326", "EPSG:28992", always_xy=True
)


def coordinates_to_rd(x, y):
    """Convert WGS84 coordinates to RD New, or retain projected RD values."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    if not np.any(finite):
        return x, y
    looks_geographic = (
        np.nanmin(x[finite]) >= -180
        and np.nanmax(x[finite]) <= 180
        and np.nanmin(y[finite]) >= -90
        and np.nanmax(y[finite]) <= 90
    )
    if not looks_geographic:
        return x, y
    x_rd, y_rd = WGS84_TO_RD.transform(x, y)
    return np.asarray(x_rd), np.asarray(y_rd)


def coordinates_to_lonlat(x, y):
    """Convert RD New coordinates, or retain coordinates already in WGS84."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    if np.any(finite):
        looks_geographic = (
            np.nanmin(x[finite]) >= -180
            and np.nanmax(x[finite]) <= 180
            and np.nanmin(y[finite]) >= -90
            and np.nanmax(y[finite]) <= 90
        )
    else:
        looks_geographic = False

    if looks_geographic:
        return x, y
    longitude, latitude = RD_TO_WGS84.transform(x, y)
    return np.asarray(longitude), np.asarray(latitude)


def build_face_polygons(longitude, latitude, faces):
    """Construct valid face polygons for a Matplotlib PolyCollection."""
    polygons = []
    node_count = longitude.size
    for face in faces:
        nodes = face[np.isfinite(face)].astype(int)
        nodes = nodes[(nodes >= 0) & (nodes < node_count)]
        if nodes.size < 3:
            continue
        x_values = longitude[nodes]
        y_values = latitude[nodes]
        valid = np.isfinite(x_values) & np.isfinite(y_values)
        if np.count_nonzero(valid) >= 3:
            polygons.append(np.column_stack((x_values[valid], y_values[valid])))
    return polygons


def build_mesh_spatial_index(flow_x, flow_y, faces):
    """Build valid mesh-face polygons and a spatial search index in RD New."""
    geometries = []
    node_count = flow_x.size
    for face in faces:
        nodes = face[np.isfinite(face)].astype(int)
        nodes = nodes[(nodes >= 0) & (nodes < node_count)]
        if nodes.size < 3:
            continue
        coordinates = np.column_stack((flow_x[nodes], flow_y[nodes]))
        if not np.all(np.isfinite(coordinates)):
            continue
        polygon = Polygon(coordinates)
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        if not polygon.is_empty and polygon.area > 0:
            geometries.append(polygon)
    if not geometries:
        raise RuntimeError("No valid flow-grid faces available for source testing")
    return geometries, STRtree(geometries)


def source_is_in_mesh(x_rd, y_rd, geometries, spatial_index):
    """Return True when a point lies in/on a face, within edge tolerance."""
    point = Point(float(x_rd), float(y_rd))
    query_geometry = (
        point.buffer(MESH_EDGE_TOLERANCE_M)
        if MESH_EDGE_TOLERANCE_M > 0
        else point
    )
    candidates = spatial_index.query(query_geometry)
    for candidate in candidates:
        # Shapely 2 returns integer indices; Shapely 1 returns geometries.
        if isinstance(candidate, (int, np.integer)):
            polygon = geometries[int(candidate)]
        else:
            polygon = candidate
        if polygon.covers(point):
            return True
        if MESH_EDGE_TOLERANCE_M > 0 and polygon.distance(point) <= MESH_EDGE_TOLERANCE_M:
            return True
    return False


def write_relevant_pli_files(records, source_directory, output_directory):
    """Write each unique relevant PLI block in RD New coordinates."""
    grouped = {}
    seen = set()
    for record in records:
        key = (str(record["source_path"].resolve()), record["block"])
        if key in seen:
            continue
        seen.add(key)
        relative_path = record["source_path"].relative_to(source_directory)
        grouped.setdefault(relative_path, []).append(
            (record["block"], record["coordinates"])
        )

    output_directory.mkdir(parents=True, exist_ok=True)
    written = []
    for relative_path, blocks in sorted(grouped.items(), key=lambda item: str(item[0])):
        output_path = output_directory / relative_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8", newline="\n") as stream:
            for block_name, coordinates in blocks:
                x_rd, y_rd = coordinates_to_rd(
                    coordinates[:, 0], coordinates[:, 1]
                )
                stream.write(str(block_name) + "\n")
                stream.write("{} 2\n".format(len(x_rd)))
                for x_value, y_value in zip(x_rd, y_rd):
                    stream.write("{:.3f}  {:.3f}\n".format(x_value, y_value))
        written.append((output_path, len(blocks)))
    return written


def automatic_extent(flow_lon, flow_lat, source_lon, source_lat):
    """Return an extent enclosing both the mesh and all source locations."""
    longitude = np.concatenate((flow_lon[np.isfinite(flow_lon)], source_lon))
    latitude = np.concatenate((flow_lat[np.isfinite(flow_lat)], source_lat))
    return [
        float(np.min(longitude) - EXTENT_PADDING_DEGREES),
        float(np.max(longitude) + EXTENT_PADDING_DEGREES),
        float(np.min(latitude) - EXTENT_PADDING_DEGREES),
        float(np.max(latitude) + EXTENT_PADDING_DEGREES),
    ]


def add_gridlines(axis):
    gridlines = axis.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=True,
        linewidth=0.4,
        color="black",
        alpha=0.45,
        linestyle="--",
    )
    gridlines.top_labels = False
    gridlines.right_labels = False
    gridlines.xlabel_style = {"size": 11}
    gridlines.ylabel_style = {"size": 11}
    gridlines.xformatter = LONGITUDE_FORMATTER
    gridlines.yformatter = LATITUDE_FORMATTER


def main():
    flow_x, flow_y, flow_faces = read_flow_grid(FLOW_GRID_FILE)
    flow_x, flow_y = coordinates_to_rd(flow_x, flow_y)
    flow_lon, flow_lat = coordinates_to_lonlat(flow_x, flow_y)
    all_source_records = collect_source_points(SOURCE_SINK_DIR)

    print("Building mesh spatial index...")
    face_geometries, spatial_index = build_mesh_spatial_index(
        flow_x, flow_y, flow_faces
    )
    source_records = []
    excluded_records = []
    for record in all_source_records:
        x_rd, y_rd = coordinates_to_rd([record["x"]], [record["y"]])
        record["x_rd"] = float(x_rd[0])
        record["y_rd"] = float(y_rd[0])
        if source_is_in_mesh(
            record["x_rd"], record["y_rd"], face_geometries, spatial_index
        ):
            source_records.append(record)
        else:
            excluded_records.append(record)

    if not source_records:
        raise RuntimeError("No PLI source endpoints lie inside the nested mesh")

    print("\nRelevant sources: {}".format(len(source_records)))
    print("Excluded outside mesh: {}".format(len(excluded_records)))

    source_x = np.asarray([record["x_rd"] for record in source_records])
    source_y = np.asarray([record["y_rd"] for record in source_records])
    source_lon, source_lat = coordinates_to_lonlat(source_x, source_y)

    for record, longitude, latitude in zip(
        source_records, source_lon, source_lat
    ):
        record["longitude"] = float(longitude)
        record["latitude"] = float(latitude)
        print(
            "{:<32s} RD=({:11.3f}, {:11.3f})  WGS84=({:.6f}, {:.6f})  [{}]".format(
                record["label"],
                record["x_rd"],
                record["y_rd"],
                record["longitude"],
                record["latitude"],
                record["file"],
            )
        )

    if excluded_records:
        print("\nOutside mesh (not exported)")
        for record in excluded_records:
            print("  {:<32s} [{}]".format(record["label"], record["file"]))

    written_files = write_relevant_pli_files(
        source_records, SOURCE_SINK_DIR, OUTPUT_SOURCE_DIR
    )
    print("\nWritten relevant RD New PLI files")
    for output_path, block_count in written_files:
        print("  {} ({} block(s))".format(output_path, block_count))

    map_extent = EXTENT
    if map_extent is None:
        map_extent = automatic_extent(
            flow_lon, flow_lat, source_lon, source_lat
        )

    tiler = cimgt.GoogleTiles(style="satellite")
    figure = plt.figure(figsize=(12, 9))
    axis = plt.axes(projection=tiler.crs)
    axis.set_extent(map_extent, crs=ccrs.PlateCarree())
    axis.add_image(tiler, ZOOM)

    face_polygons = build_face_polygons(flow_lon, flow_lat, flow_faces)
    collection = PolyCollection(
        face_polygons,
        facecolors=FLOW_FACE_COLOR,
        edgecolors=FLOW_EDGE_COLOR,
        linewidths=0.12,
        alpha=0.38,
        transform=ccrs.PlateCarree(),
        zorder=20,
    )
    axis.add_collection(collection)

    color_map = plt.get_cmap("tab20")
    source_handles = []
    for source_number, record in enumerate(source_records):
        color = color_map(source_number % color_map.N)
        axis.scatter(
            record["longitude"],
            record["latitude"],
            marker="o",
            s=SOURCE_MARKER_SIZE,
            facecolor=color,
            edgecolor="black",
            linewidth=0.8,
            transform=ccrs.PlateCarree(),
            zorder=40,
        )
        source_handles.append(
            mlines.Line2D(
                [], [], marker="o", linestyle="None",
                markerfacecolor=color, markeredgecolor="black",
                markersize=7, label=record["label"],
            )
        )
        if LABEL_SOURCE_POINTS:
            axis.annotate(
                record["label"],
                xy=(record["longitude"], record["latitude"]),
                xytext=(5, 5),
                textcoords="offset points",
                color="white",
                fontsize=8,
                fontweight="bold",
                bbox={
                    "boxstyle": "round,pad=0.18",
                    "facecolor": "black",
                    "edgecolor": color,
                    "alpha": 0.72,
                },
                transform=ccrs.PlateCarree(),
                zorder=41,
            )

    add_gridlines(axis)
    flow_handle = mpatches.Patch(
        facecolor=FLOW_FACE_COLOR,
        edgecolor=FLOW_EDGE_COLOR,
        alpha=0.6,
        label="D-Flow FM domain",
    )
    legend = axis.legend(
        handles=[flow_handle] + source_handles,
        loc="upper left",
        frameon=True,
        fontsize=9,
        ncol=1 if len(source_handles) <= 12 else 2,
    )
    legend.get_frame().set_alpha(0.80)
    legend.get_frame().set_facecolor("black")
    for text in legend.get_texts():
        text.set_color("white")

    axis.set_title(
        "D-Flow FM domain and source locations ({} points)".format(
            len(source_records)
        ),
        fontsize=14,
    )
    plt.show()


if __name__ == "__main__":
    main()
