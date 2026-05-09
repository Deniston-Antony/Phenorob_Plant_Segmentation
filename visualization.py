"""Minimal LAS → Open3D viewer. Edit LAS_PATH if your file name changes."""

from pathlib import Path

import laspy
import numpy as np
import open3d as o3d

# Point this at your file (in data/)

LAS_PATH = Path(__file__).resolve().parent.parent / "P147" / "230621pc_kinematic_calibration_preprocessed.las"

# Your LAS has ~30M points; drawing all of them will freeze or crash most PCs.
# This keeps about N points by taking every stride-th point after load.
MAX_POINTS = 30_000_000


# 1) Load LAS (whole file into memory — needs enough RAM + patience on huge files)
las = laspy.read(LAS_PATH)

# 2) XYZ — subsample with stride so Open3D stays responsive
n = len(las.x)
print(n)
stride = max(1, n // MAX_POINTS)
points = np.column_stack(
    (np.asarray(las.x)[::stride], np.asarray(las.y)[::stride], np.asarray(las.z)[::stride])
).astype(np.float64)

# 3) Open3D cloud
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(points)

# Optional: RGB if the LAS has it
dims = set(las.point_format.dimension_names)
if {"red", "green", "blue"}.issubset(dims):
    r = np.asarray(las.red)[::stride].astype(np.float64)
    g = np.asarray(las.green)[::stride].astype(np.float64)
    b = np.asarray(las.blue)[::stride].astype(np.float64)
    peak = max(float(r.max()), float(g.max()), float(b.max()), 1.0)
    scale = 65535.0 if peak > 255.0 else 255.0
    colors = np.column_stack((r, g, b)) / scale
    pcd.colors = o3d.utility.Vector3dVector(np.clip(colors, 0.0, 1.0))

# 4) Center (helps if coordinates are huge / cloud looks “empty”)
pcd.translate(-pcd.get_center())

print(f"Loaded {n:,} points from LAS; showing {len(pcd.points):,} (stride={stride}).")

# 5) Visualize
o3d.visualization.draw_geometries([pcd])
