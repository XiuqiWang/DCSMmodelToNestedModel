#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Create child-model spatial coefficient forcing from a DCSM EXT file.

The DCSM EXT file is the authority: only referenced blocks for friction,
horizontal viscosity/diffusivity and Secchi depth are considered. Their order,
operand, method and value are retained. Polygon files are transformed to RD New
and included only when they affect the child mesh. Scattered XYZ data are
cropped with a buffer and checked for interpolation coverage.

Dependencies:
    conda install -c conda-forge numpy xarray netcdf4 pyproj shapely scipy
"""

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import re

import numpy as np
import xarray as xr
from pyproj import CRS, Transformer
from scipy.spatial import ConvexHull
from shapely.geometry import GeometryCollection, MultiPolygon, Point, Polygon
from shapely.ops import unary_union
from shapely.prepared import prep


# =============================================================================
# USER SETTINGS
# =============================================================================

PROJECT_DIRECTORY = Path(r"C:\dev\Python\DCSMmodelToNestedModel")
GENERAL_DIRECTORY = PROJECT_DIRECTORY / "General"

# Set this to the original old-style DCSM external-forcing file containing the
# friction, viscosity, diffusivity and Secchi blocks.
DCSM_EXT_FILE = GENERAL_DIRECTORY / "../DCSM_files" / "DCSM-FM_3D_0_5nm.ext"

CHILD_GRID_FILE = PROJECT_DIRECTORY / "Nested_grid" / "Full_net_bedlevel.nc"
OUTPUT_DIRECTORY = PROJECT_DIRECTORY / "Nested_general"
OUTPUT_EXT_FILE = OUTPUT_DIRECTORY / "FlowFM_spatial_coefficients_new.ext"
EXT_FILE_PREFIX = "general"

CHILD_GRID_CRS = CRS.from_epsg(28992)
DEFAULT_SOURCE_CRS = CRS.from_epsg(4326)

# Set False only when all source POL/XYZ files are known to use RD New.
ALLOW_COORDINATE_BASED_CRS_DETECTION = True

# FILETYPE 7 interpolation requires samples outside the model boundary.
XYZ_BUFFER_M = 40_000.0

# A DCSM polygon covering this fraction of the child footprint is treated as a
# domain-wide baseline and replaced by nested_model_domain.pol.
BASELINE_COVERAGE_FRACTION = 0.999

UNION_BATCH_SIZE = 2_000
MAXIMUM_HULL_TEST_POINTS = 200_000

TARGET_QUANTITIES = {
    "frictioncoefficient",
    "horizontaleddyviscositycoefficient",
    "horizontaleddydiffusivitycoefficient",
    "secchidepth",
}

FACE_NODE_CANDIDATES = [
    "mesh2d_face_nodes", "Mesh2_face_nodes", "NetElemNode",
    "mesh2d_face_node_connectivity", "face_nodes",
]
NODE_X_CANDIDATES = ["mesh2d_node_x", "NetNode_x", "netnode_x"]
NODE_Y_CANDIDATES = ["mesh2d_node_y", "NetNode_y", "netnode_y"]
BED_LEVEL_CANDIDATES = [
    "mesh2d_flowelem_bl", "mesh2d_face_z", "FlowElem_bl", "flowelem_bl",
]


# =============================================================================
# HELPERS
# =============================================================================

def finite_numeric(values: np.ndarray) -> np.ndarray:
    out = np.asarray(values, dtype=np.float64)
    out[~np.isfinite(out)] = np.nan
    out[np.abs(out) > 1.0e30] = np.nan
    out[np.isclose(out, -999.0, rtol=0.0, atol=1.0e-10)] = np.nan
    return out


def first_existing(ds: xr.Dataset, candidates: Sequence[str]) -> Optional[str]:
    for name in candidates:
        if name in ds.variables:
            return name
    return None


def geometry_parts(geometry) -> Iterable[Polygon]:
    if geometry is None or geometry.is_empty:
        return
    if isinstance(geometry, Polygon):
        yield geometry
    elif isinstance(geometry, (MultiPolygon, GeometryCollection)):
        for item in geometry.geoms:
            for part in geometry_parts(item):
                yield part


def repair_geometry(geometry):
    if geometry is None or geometry.is_empty:
        return geometry
    if not geometry.is_valid:
        geometry = geometry.buffer(0)
    return geometry


def looks_geographic(x: np.ndarray, y: np.ndarray) -> bool:
    valid = np.isfinite(x) & np.isfinite(y)
    if not np.any(valid):
        raise ValueError("No finite coordinates available for CRS detection")
    return bool(
        np.nanmax(np.abs(x[valid])) <= 180.0
        and np.nanmax(np.abs(y[valid])) <= 90.0
    )


def coordinates_to_child_crs(
    x: np.ndarray, y: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, str]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    geographic = (
        looks_geographic(x, y)
        if ALLOW_COORDINATE_BASED_CRS_DETECTION
        else DEFAULT_SOURCE_CRS.is_geographic
    )
    source_crs = DEFAULT_SOURCE_CRS if geographic else CHILD_GRID_CRS
    if source_crs == CHILD_GRID_CRS:
        return x, y, CHILD_GRID_CRS.to_string()
    transformer = Transformer.from_crs(
        source_crs, CHILD_GRID_CRS, always_xy=True
    )
    xx, yy = transformer.transform(x, y)
    return np.asarray(xx), np.asarray(yy), (
        "{} -> {}".format(source_crs.to_string(), CHILD_GRID_CRS.to_string())
    )


def safe_name(text: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("._")
    return name or "spatial_forcing"


def ext_output_path(filename: str) -> str:
    prefix = EXT_FILE_PREFIX.strip("/\\")
    return prefix + "/" + filename if prefix else filename


# =============================================================================
# CHILD DOMAIN
# =============================================================================

def read_child_domain(grid_file: Path):
    print("Reading child grid: {}".format(grid_file))
    with xr.open_dataset(
        grid_file, decode_times=False, mask_and_scale=False, engine="netcdf4"
    ) as ds:
        x_name = first_existing(ds, NODE_X_CANDIDATES)
        y_name = first_existing(ds, NODE_Y_CANDIDATES)
        face_name = first_existing(ds, FACE_NODE_CANDIDATES)
        if not x_name or not y_name or not face_name:
            raise KeyError(
                "Could not find node coordinates and face connectivity. "
                "Available variables: {}".format(sorted(ds.variables))
            )
        node_x = finite_numeric(ds[x_name].values).reshape(-1)
        node_y = finite_numeric(ds[y_name].values).reshape(-1)
        connectivity = ds[face_name]
        face_nodes = np.asarray(connectivity.values)
        if face_nodes.ndim != 2:
            raise ValueError("Face connectivity must be two-dimensional")
        if face_nodes.shape[0] <= 8 and face_nodes.shape[1] > face_nodes.shape[0]:
            face_nodes = face_nodes.T
        start_index = int(connectivity.attrs.get("start_index", 1))
        fill_value = connectivity.attrs.get("_FillValue", -999)

        bed_name = first_existing(ds, BED_LEVEL_CANDIDATES)
        bed = None
        if bed_name:
            candidate = finite_numeric(ds[bed_name].values).reshape(-1)
            if candidate.size == face_nodes.shape[0]:
                bed = candidate
                print("Filtering missing faces using bed level: {}".format(bed_name))
            else:
                print("Bed variable {} has incompatible size; not used".format(bed_name))

    face_polygons = []
    skipped_missing_bed = 0
    for face_index, raw in enumerate(face_nodes):
        if bed is not None and not np.isfinite(bed[face_index]):
            skipped_missing_bed += 1
            continue
        raw = np.asarray(raw)
        valid = np.isfinite(raw) & (raw != fill_value) & (raw >= start_index)
        indices = raw[valid].astype(np.int64) - start_index
        if indices.size < 3 or np.any(indices >= node_x.size):
            continue
        coordinates = np.column_stack((node_x[indices], node_y[indices]))
        if not np.all(np.isfinite(coordinates)):
            continue
        polygon = repair_geometry(Polygon(coordinates))
        for part in geometry_parts(polygon):
            if part.area > 0.0:
                face_polygons.append(part)

    if not face_polygons:
        raise RuntimeError("No valid child faces were constructed")
    print("Constructed {:,} child faces".format(len(face_polygons)))
    if skipped_missing_bed:
        print("Skipped {:,} faces with missing bed level".format(skipped_missing_bed))

    partial = []
    for start in range(0, len(face_polygons), UNION_BATCH_SIZE):
        partial.append(unary_union(face_polygons[start:start + UNION_BATCH_SIZE]))
    domain = repair_geometry(unary_union(partial))
    if domain is None or domain.is_empty:
        raise RuntimeError("Child-domain union is empty")
    print("Child footprint: {:.3f} km2".format(domain.area / 1.0e6))
    return domain


# =============================================================================
# OLD-STYLE EXT PARSING
# =============================================================================

def parse_old_ext(path: Path) -> List[List[Tuple[str, str]]]:
    blocks = []
    current = []
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith(("#", "*", ";")):
            if current:
                blocks.append(current)
                current = []
            continue
        if "=" not in raw_line:
            continue
        key, value = raw_line.split("=", 1)
        key = key.strip()
        value = value.split("#", 1)[0].strip()
        if key.lower() == "quantity" and current:
            blocks.append(current)
            current = []
        current.append((key, value))
    if current:
        blocks.append(current)
    return blocks


def block_dict(block: Sequence[Tuple[str, str]]) -> Dict[str, str]:
    return {key.lower(): value for key, value in block}


def replace_block_value(
    block: Sequence[Tuple[str, str]], key_wanted: str, value_new: str
) -> List[Tuple[str, str]]:
    result = []
    found = False
    for key, value in block:
        if key.lower() == key_wanted.lower():
            result.append((key, value_new))
            found = True
        else:
            result.append((key, value))
    if not found:
        result.append((key_wanted.upper(), value_new))
    return result


def resolve_referenced_file(raw_name: str) -> Path:
    cleaned = raw_name.strip().strip('"\'').replace("\\", "/")
    raw_path = Path(cleaned)
    candidates = []
    if raw_path.is_absolute():
        candidates.append(raw_path)
    candidates.extend([
        DCSM_EXT_FILE.parent / raw_path,
        GENERAL_DIRECTORY / raw_path.name,
        PROJECT_DIRECTORY / raw_path,
    ])
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            resolved = candidate
        if resolved.is_file():
            return resolved
    raise FileNotFoundError(
        "Cannot resolve {!r}. Tried: {}".format(
            raw_name, [str(item) for item in candidates]
        )
    )


# =============================================================================
# POLYGON I/O
# =============================================================================

def parse_pol_file(path: Path) -> Tuple[List[Tuple[str, object]], str]:
    raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    lines = [
        line.strip() for line in raw_lines
        if line.strip() and not line.lstrip().startswith(("*", "#", ";"))
    ]
    raw_blocks = []
    position = 0
    all_x = []
    all_y = []
    while position < len(lines):
        name = lines[position]
        position += 1
        if position >= len(lines):
            raise ValueError("Missing dimensions after {} in {}".format(name, path))
        dimensions = lines[position].split()
        position += 1
        if len(dimensions) < 2:
            raise ValueError("Invalid dimensions for {} in {}".format(name, path))
        count, columns = int(dimensions[0]), int(dimensions[1])
        if count < 3 or columns < 2:
            raise ValueError("Invalid polygon size for {} in {}".format(name, path))
        coordinates = []
        for _ in range(count):
            if position >= len(lines):
                raise ValueError("Unexpected end of {}".format(path))
            fields = lines[position].split()
            position += 1
            coordinates.append((float(fields[0]), float(fields[1])))
        array = np.asarray(coordinates, dtype=np.float64)
        raw_blocks.append((name, array))
        all_x.extend(array[:, 0])
        all_y.extend(array[:, 1])

    xx_all, yy_all, description = coordinates_to_child_crs(
        np.asarray(all_x), np.asarray(all_y)
    )
    transformed = []
    cursor = 0
    for name, array in raw_blocks:
        count = array.shape[0]
        geometry = repair_geometry(Polygon(np.column_stack((
            xx_all[cursor:cursor + count], yy_all[cursor:cursor + count]
        ))))
        cursor += count
        for part_number, part in enumerate(geometry_parts(geometry), 1):
            transformed.append(("{}_part{:03d}".format(name, part_number), part))
    return transformed, description


def write_pol_file(path: Path, named_polygons: Sequence[Tuple[str, Polygon]]) -> int:
    block_count = 0
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for original_name, geometry in named_polygons:
            for polygon in geometry_parts(geometry):
                if polygon.area <= 0.01:
                    continue
                block_count += 1
                coordinates = np.asarray(polygon.exterior.coords, dtype=np.float64)
                output.write("{}_{:03d}\n".format(safe_name(original_name), block_count))
                output.write("{} 2\n".format(coordinates.shape[0]))
                for x_value, y_value in coordinates:
                    output.write("{:.3f}  {:.3f}\n".format(x_value, y_value))
                if polygon.interiors:
                    print(
                        "  WARNING: {} contains {} interior ring(s); old POL "
                        "output writes exterior rings only".format(
                            original_name, len(polygon.interiors)
                        )
                    )
    return block_count


def analyse_polygon_file(path: Path, child_domain):
    blocks, transformation = parse_pol_file(path)
    intersecting = []
    intersections = []
    for name, polygon in blocks:
        if polygon.intersects(child_domain):
            intersecting.append((name, polygon))
            intersections.append(polygon.intersection(child_domain))
    covered_geometry = unary_union(intersections) if intersections else None
    coverage = (
        covered_geometry.area / child_domain.area
        if covered_geometry is not None and not covered_geometry.is_empty
        else 0.0
    )
    return intersecting, coverage, transformation


# =============================================================================
# XYZ I/O AND COVERAGE
# =============================================================================

def read_xyz(path: Path) -> np.ndarray:
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("*", "#", ";")):
            continue
        fields = stripped.split()
        if len(fields) < 3:
            continue
        try:
            rows.append((float(fields[0]), float(fields[1]), float(fields[2])))
        except ValueError:
            continue
    if not rows:
        raise ValueError("No XYZ samples found in {}".format(path))
    return np.asarray(rows, dtype=np.float64)


def crop_xyz(path: Path, output_path: Path, child_domain):
    source = read_xyz(path)
    xx, yy, transformation = coordinates_to_child_crs(source[:, 0], source[:, 1])
    values = source[:, 2]
    region = child_domain.buffer(XYZ_BUFFER_M)
    min_x, min_y, max_x, max_y = region.bounds
    candidates = np.flatnonzero(
        (xx >= min_x) & (xx <= max_x) & (yy >= min_y) & (yy <= max_y)
        & np.isfinite(values)
    )
    prepared = prep(region)
    keep = np.asarray([
        index for index in candidates
        if prepared.covers(Point(float(xx[index]), float(yy[index])))
    ], dtype=np.int64)
    if keep.size < 3:
        raise RuntimeError("Too few XYZ samples remain after cropping {}".format(path))

    hull_indices = keep
    if hull_indices.size > MAXIMUM_HULL_TEST_POINTS:
        selection = np.linspace(
            0, hull_indices.size - 1, MAXIMUM_HULL_TEST_POINTS, dtype=int
        )
        hull_indices = hull_indices[selection]
    hull = Polygon(np.column_stack((xx[hull_indices], yy[hull_indices]))[
        ConvexHull(np.column_stack((xx[hull_indices], yy[hull_indices]))).vertices
    ])
    uncovered = child_domain.difference(hull.buffer(0.01)).area
    uncovered_fraction = uncovered / child_domain.area
    if uncovered_fraction > 1.0e-8:
        raise RuntimeError(
            "Cropped XYZ convex hull does not cover {:.4%} of the child domain. "
            "Increase XYZ_BUFFER_M or check source coverage.".format(
                uncovered_fraction
            )
        )

    data = np.column_stack((xx[keep], yy[keep], values[keep]))
    np.savetxt(output_path, data, fmt=["%.3f", "%.3f", "%.10g"], delimiter="  ")
    return source.shape[0], keep.size, transformation


# =============================================================================
# PROCESSING AND EXT WRITING
# =============================================================================

def make_output_name(source: Path) -> str:
    stem = safe_name(source.stem)
    suffix = source.suffix.lower()
    if suffix == ".xyz":
        return stem + "_child_rd.xyz"
    if suffix in {".pol", ".pli"}:
        return stem + "_child_rd.pol"
    return stem + "_child" + suffix


def process_referenced_file(
    source: Path,
    filetype: int,
    child_domain,
    cache: Dict[Tuple[str, int], Optional[str]],
    domain_output_name: str,
) -> Optional[str]:
    key = (str(source.resolve()).lower(), filetype)
    if key in cache:
        return cache[key]

    suffix = source.suffix.lower()
    if filetype == 10 or suffix in {".pol", ".pli"}:
        intersecting, coverage, transformation = analyse_polygon_file(
            source, child_domain
        )
        if not intersecting:
            print("  EXCLUDED, no child intersection: {}".format(source.name))
            cache[key] = None
            return None
        if coverage >= BASELINE_COVERAGE_FRACTION:
            print(
                "  BASELINE ({:.3%} coverage): {} -> {}".format(
                    coverage, source.name, domain_output_name
                )
            )
            cache[key] = domain_output_name
            return domain_output_name

        output_name = make_output_name(source)
        count = write_pol_file(OUTPUT_DIRECTORY / output_name, intersecting)
        print(
            "  INCLUDED polygon: {} -> {} ({} block(s), {:.3%} child "
            "coverage, {})".format(
                source.name, output_name, count, coverage, transformation
            )
        )
        cache[key] = output_name
        return output_name

    if filetype == 7 or suffix == ".xyz":
        output_name = make_output_name(source)
        original, retained, transformation = crop_xyz(
            source, OUTPUT_DIRECTORY / output_name, child_domain
        )
        print(
            "  INCLUDED XYZ: {} -> {} ({:,}/{:,} samples, {})".format(
                source.name, output_name, retained, original, transformation
            )
        )
        cache[key] = output_name
        return output_name

    raise ValueError(
        "Unsupported spatial file {} with FILETYPE {}".format(source, filetype)
    )


def write_ext(path: Path, blocks: Sequence[Sequence[Tuple[str, str]]]) -> None:
    lines = [
        "# Automatically selected from: {}".format(DCSM_EXT_FILE),
        "# Spatial blocks retain their original DCSM order and settings.",
        "",
    ]
    for block in blocks:
        for key, value in block:
            lines.append("{:<13}= {}".format(key.upper(), value))
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    for required in [GENERAL_DIRECTORY, DCSM_EXT_FILE, CHILD_GRID_FILE]:
        if not required.exists():
            raise FileNotFoundError(required)
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    child_domain = read_child_domain(CHILD_GRID_FILE)
    domain_output_name = "nested_model_domain.pol"
    domain_blocks = [
        ("nested_model_domain", polygon)
        for polygon in geometry_parts(child_domain)
    ]
    count = write_pol_file(
        OUTPUT_DIRECTORY / domain_output_name, domain_blocks
    )
    print("Wrote child-domain polygon: {} ({} block(s))".format(
        domain_output_name, count
    ))

    all_blocks = parse_old_ext(DCSM_EXT_FILE)
    relevant = []
    for position, block in enumerate(all_blocks, 1):
        values = block_dict(block)
        quantity = values.get("quantity", "").lower()
        if quantity in TARGET_QUANTITIES:
            relevant.append((position, block))
    if not relevant:
        raise RuntimeError(
            "No target spatial coefficient blocks found in {}".format(
                DCSM_EXT_FILE
            )
        )
    print("Found {} relevant DCSM EXT block(s)".format(len(relevant)))

    output_blocks = []
    cache = {}
    for original_position, block in relevant:
        values = block_dict(block)
        quantity = values["quantity"]
        filename = values.get("filename")
        if not filename:
            raise ValueError("EXT block {} has no FILENAME".format(original_position))
        try:
            filetype = int(float(values.get("filetype", "0")))
        except ValueError:
            raise ValueError(
                "Invalid FILETYPE in EXT block {}".format(original_position)
            )
        source = resolve_referenced_file(filename)
        print("\nEXT block {}: {} -> {}".format(
            original_position, quantity, source.name
        ))
        output_name = process_referenced_file(
            source, filetype, child_domain, cache, domain_output_name
        )
        if output_name is None:
            continue
        updated = replace_block_value(
            block, "filename", ext_output_path(output_name)
        )
        output_blocks.append(updated)

    if not output_blocks:
        raise RuntimeError("No relevant spatial blocks affect the child domain")
    write_ext(OUTPUT_EXT_FILE, output_blocks)

    print("\nSummary")
    print("  Relevant input blocks: {}".format(len(relevant)))
    print("  Included output blocks: {}".format(len(output_blocks)))
    print("  Excluded blocks: {}".format(len(relevant) - len(output_blocks)))
    print("  Output EXT: {}".format(OUTPUT_EXT_FILE))
    print("\nGenerated files")
    for path in sorted(OUTPUT_DIRECTORY.iterdir()):
        if path.is_file():
            print("  {}".format(path.name))


if __name__ == "__main__":
    main()
