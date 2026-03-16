"""
grid_prioritize.py — Grid point prioritization for NRGRank

Pre-scores binding site grid points using the precomputed cf_list (MIF)
to rank and filter grid points before exhaustive ligand evaluation.
This can provide ~2x speedup by skipping unfavorable grid positions.

Usage:
    from nrgrank.grid_prioritize import score_grid_points, prioritize_grid_points

Apache-2.0 © 2026 Le Bonhomme Pharma
"""

import numpy as np
from numba import njit


@njit
def score_grid_points(cf_list):
    """
    Score each grid cell by summing favorable (negative) energies across atom types.

    The cf_list is a 4D array [x, y, z, atom_type] from get_cf_list().
    A cell with many favorable interactions across atom types is a good
    binding site position.

    Args:
        cf_list: 4D numpy array of shape (nx, ny, nz, n_types)

    Returns:
        3D numpy array of shape (nx, ny, nz) with aggregate score per cell.
        Lower (more negative) = more favorable.
    """
    nx, ny, nz, nt = cf_list.shape
    scores = np.full((nx, ny, nz), 1e8, dtype=np.float32)

    for x in range(nx):
        for y in range(ny):
            for z in range(nz):
                total = np.float32(0.0)
                n_favorable = 0
                for t in range(nt):
                    val = cf_list[x, y, z, t]
                    if val < 0.0:
                        total += val
                        n_favorable += 1
                if n_favorable > 0:
                    scores[x, y, z] = total
    return scores


@njit
def _assign_point_scores(binding_site_grid, grid_scores, min_xyz, cell_width):
    """Assign scores to each binding site test dot from the 3D grid scores."""
    n_points = len(binding_site_grid)
    point_scores = np.full(n_points, np.float32(1e8), dtype=np.float32)

    gs_x, gs_y, gs_z = grid_scores.shape

    for i in range(n_points):
        gi_x = int((binding_site_grid[i, 0] - min_xyz[0]) / cell_width)
        gi_y = int((binding_site_grid[i, 1] - min_xyz[1]) / cell_width)
        gi_z = int((binding_site_grid[i, 2] - min_xyz[2]) / cell_width)

        if 0 <= gi_x < gs_x and 0 <= gi_y < gs_y and 0 <= gi_z < gs_z:
            point_scores[i] = grid_scores[gi_x, gi_y, gi_z]

    return point_scores


def prioritize_grid_points(binding_site_grid, grid_scores, min_xyz, cell_width,
                           top_k_percent=50.0):
    """
    Rank binding site test dots by their grid cell score and keep top K%.

    Args:
        binding_site_grid: Nx3 array of test dot coordinates
        grid_scores: 3D array from score_grid_points()
        min_xyz: grid origin (from index_cube_min_xyz.npy)
        cell_width: cell width (from index_cube_cell_width.npy)
        top_k_percent: percentage of grid points to keep (default 50)

    Returns:
        filtered_grid: subset of binding_site_grid sorted by score (most favorable first)
        kept_indices: indices mapping back to original grid
        point_scores: scores for all original points
    """
    point_scores = _assign_point_scores(binding_site_grid, grid_scores,
                                        min_xyz, cell_width)

    sorted_indices = np.argsort(point_scores)
    n_keep = max(1, int(len(binding_site_grid) * top_k_percent / 100.0))
    kept_indices = sorted_indices[:n_keep]

    filtered_grid = binding_site_grid[kept_indices]
    return filtered_grid, kept_indices, point_scores
