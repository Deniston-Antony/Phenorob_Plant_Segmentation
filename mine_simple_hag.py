"""
HAG-only soil / plant separation.

HAG = Height Above Ground

Pipeline:
1. Read LAS point cloud.
2. Divide XY area into small grid cells.
3. Estimate ground height in each cell using low Z values.
4. Compute HAG for every point.
5. Small HAG  -> soil.
6. Large HAG  -> plant.
7. Visualize and save plant-only point cloud.
"""

from pathlib import Path

import laspy
import numpy as np
import open3d as o3d


# ============================================================
# 1. USER SETTINGS
# ============================================================

LAS_PATH = Path(__file__).resolve().parent.parent / "P147" / "230621pc_kinematic_calibration_preprocessed.las"

OUTPUT_PLANTS_PLY = Path(__file__).resolve().parent / "plants_only_hag.ply"

MAX_POINTS_VIEW = 1_000_000
MAX_POINTS_GROUND = 3_000_000

CHUNK_SIZE = 2_000_000

GRID_CELL = 0.10          # 10 cm grid cell
GROUND_QUANTILE = 0.05    # use 5th percentile Z as local ground

HAG_SOIL_MAX = 0.05       # <= 5 cm above ground = soil
HAG_VEG_MIN = 0.08        # >= 8 cm above ground = plant

VISUALIZE = True
SAVE_PLY = True


# ============================================================
# 2. GROUND GRID CLASS - MANUAL METHOD
# ============================================================

class GroundGrid:
    def __init__(self, x0, y0, nx, ny, cell, z_ground):
        self.x0 = x0
        self.y0 = y0
        self.nx = nx
        self.ny = ny
        self.cell = cell
        self.z_ground = z_ground

    def hag(self, x, y, z):
        """
        Calculate Height Above Ground for each point.
        """

        # Convert real X coordinate into grid index
        ix = np.floor((x - self.x0) / self.cell).astype(np.int64)

        # Convert real Y coordinate into grid index
        iy = np.floor((y - self.y0) / self.cell).astype(np.int64)

        # Check whether point is inside the grid
        valid = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)

        # Create empty HAG array filled with NaN
        hag_values = np.full_like(z, np.nan, dtype=np.float64)

        # HAG = point height - local ground height
        hag_values[valid] = z[valid] - self.z_ground[ix[valid], iy[valid]]

        return hag_values


# ============================================================
# 3. FILL EMPTY GRID CELLS
# ============================================================

def fill_nan_cells(grid):
    """
    Some grid cells may have no points.
    This fills empty cells using the average ground height.
    """

    if np.all(np.isfinite(grid)):
        return grid

    filled = grid.copy()

    mean_value = float(np.nanmean(filled[np.isfinite(filled)]))

    filled = np.where(np.isfinite(filled), filled, mean_value)

    return filled


# ============================================================
# 4. BUILD LOCAL GROUND GRID
# ============================================================

def build_ground_grid(x, y, z, cell, q):
    """
    Estimate local ground height for each XY grid cell.
    """

    xmin = float(np.min(x))
    ymin = float(np.min(y))
    xmax = float(np.max(x))
    ymax = float(np.max(y))

    nx = int(np.ceil((xmax - xmin) / cell)) + 1
    ny = int(np.ceil((ymax - ymin) / cell)) + 1

    ix = np.floor((x - xmin) / cell).astype(np.int64)
    iy = np.floor((y - ymin) / cell).astype(np.int64)

    ix = np.clip(ix, 0, nx - 1)
    iy = np.clip(iy, 0, ny - 1)

    ground = np.full((nx, ny), np.nan, dtype=np.float64)

    flat_cell_id = ix * ny + iy

    print(f"Flat cell id: {flat_cell_id}")

    order = np.argsort(flat_cell_id)

    flat_sorted = flat_cell_id[order]
    z_sorted = z[order]

    split_points = np.flatnonzero(np.diff(flat_sorted)) + 1
    starts = np.insert(split_points, 0, 0)
    ends = np.append(split_points, len(z_sorted))

    for start, end in zip(starts, ends):
        cell_id = int(flat_sorted[start])

        i = cell_id // ny
        j = cell_id % ny

        z_values_inside_cell = z_sorted[start:end]

        ground[i, j] = float(np.quantile(z_values_inside_cell, q))

    ground = fill_nan_cells(ground)

    return GroundGrid(
        x0=xmin,
        y0=ymin,
        nx=nx,
        ny=ny,
        cell=cell,
        z_ground=ground,
    )


# ============================================================
# 5. LOAD LAS POINTS SAFELY
# ============================================================

def load_las_subsampled(las_path):
    """
    Load LAS in chunks to avoid memory crash.
    """

    with laspy.open(las_path) as reader:
        total_points = int(reader.header.point_count)

        stride_view = max(1, total_points // MAX_POINTS_VIEW)
        stride_ground = max(1, total_points // MAX_POINTS_GROUND)

        print(f"Total LAS points: {total_points:,}")
        print(f"View stride: {stride_view}")
        print(f"Ground stride: {stride_ground}")

        x_view, y_view, z_view = [], [], []
        x_ground, y_ground, z_ground = [], [], [] 

        global_index = 0

        for points in reader.chunk_iterator(CHUNK_SIZE):
            x = np.asarray(points.x, dtype=np.float64)
            y = np.asarray(points.y, dtype=np.float64)
            z = np.asarray(points.z, dtype=np.float64)

            n = len(x)

            indices = np.arange(global_index, global_index + n)

            take_view = (indices % stride_view) == 0
            take_ground = (indices % stride_ground) == 0

            x_view.append(x[take_view])
            y_view.append(y[take_view])
            z_view.append(z[take_view])

            x_ground.append(x[take_ground])
            y_ground.append(y[take_ground])
            z_ground.append(z[take_ground])

            global_index += n

    return (
        np.concatenate(x_view),
        np.concatenate(y_view),
        np.concatenate(z_view),
        np.concatenate(x_ground),
        np.concatenate(y_ground),
        np.concatenate(z_ground),
    )


# ============================================================
# 6. MAIN PIPELINE
# ============================================================

def main():
    x_v, y_v, z_v, x_g, y_g, z_g = load_las_subsampled(LAS_PATH)

    print("\nBuilding local ground surface...")

    ground_grid = build_ground_grid(
        x=x_g,
        y=y_g,
        z=z_g,
        cell=GRID_CELL,
        q=GROUND_QUANTILE,
    )

    print("Ground grid created.")
    print(f"Grid size: {ground_grid.nx} x {ground_grid.ny}")

    print("\nComputing Height Above Ground...")

    hag = ground_grid.hag(x_v, y_v, z_v)

    soil_mask = np.isfinite(hag) & (hag <= HAG_SOIL_MAX)
    plant_mask = np.isfinite(hag) & (hag >= HAG_VEG_MIN)
    ambiguous_mask = ~(soil_mask | plant_mask)

    print("\nClassification result:")
    print(f"Soil points:      {int(np.sum(soil_mask)):,}")
    print(f"Plant points:     {int(np.sum(plant_mask)):,}")
    print(f"Ambiguous points: {int(np.sum(ambiguous_mask)):,}")

    xyz = np.column_stack((x_v, y_v, z_v))

    pcd_all = o3d.geometry.PointCloud()
    pcd_all.points = o3d.utility.Vector3dVector(xyz)

    colors = np.zeros((xyz.shape[0], 3))

    colors[soil_mask] = [0.55, 0.55, 0.55]       # soil = grey
    colors[plant_mask] = [0.05, 0.85, 0.10]      # plant = green
    colors[ambiguous_mask] = [0.95, 0.85, 0.10]  # uncertain = yellow

    pcd_all.colors = o3d.utility.Vector3dVector(colors)

    plant_indices = np.where(plant_mask | ambiguous_mask)[0]
    plants_only = pcd_all.select_by_index(plant_indices)

    if SAVE_PLY:
        o3d.io.write_point_cloud(str(OUTPUT_PLANTS_PLY), plants_only)
        print(f"\nSaved plant-only file: {OUTPUT_PLANTS_PLY}")

    if VISUALIZE:
        center = pcd_all.get_center()

        pcd_all.translate(-center)
        plants_only.translate(-center)

        o3d.visualization.draw_geometries(
            [pcd_all],
            window_name="HAG result: grey=soil, green=plants, yellow=ambiguous",
        )

        plants_only.paint_uniform_color([0.05, 0.85, 0.10])

        o3d.visualization.draw_geometries(
            [plants_only],
            window_name="Plants only after soil removal",
        )


if __name__ == "__main__":
    main()