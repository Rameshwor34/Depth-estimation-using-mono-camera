"""Line-level profile of the optimized seam welder on the 1.5M-vertex bench mesh."""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import bench_weld as b  # builds the mesh and runs the A/B timing first (~10 s)
from line_profiler import LineProfiler

profiler = LineProfiler()
wrapped = profiler(b._weld_cube_seams)
for _ in range(3):
    wrapped(b.points, b.colors, b.triangles, b.grids, **b.kwargs)
profiler.print_stats(output_unit=1e-3)  # milliseconds