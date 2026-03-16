"""
spectrophore.py — 1D fingerprint encoding 3D property distributions

4 properties × 12 angular bins (icosahedral faces) × 3 radial shells = 144 floats.
Compatible with the C++ Spectrophore.h implementation in FlexAIDdS.

Usage:
    from nrgrank.spectrophore import (
        compute_spectrophore_from_cf,
        compute_spectrophore_from_ligand,
        spectrophore_tanimoto
    )

Apache-2.0 © 2026 Le Bonhomme Pharma
"""

import numpy as np
from numba import njit

N_PROPERTIES = 4
N_ANGULAR = 12
N_RADIAL = 3
DESCRIPTOR_SIZE = N_PROPERTIES * N_ANGULAR * N_RADIAL  # 144

RADIAL_SHELLS = np.array([2.0, 4.0, 6.0], dtype=np.float32)

# 12 icosahedral vertices (normalized) — matches C++ Spectrophore.h
_PHI = (1.0 + np.sqrt(5.0)) / 2.0
_ICO_NORM = np.sqrt(1.0 + _PHI * _PHI)
ICO_NORMALS = np.array([
    [0.0, 1.0, _PHI],
    [0.0, -1.0, _PHI],
    [0.0, 1.0, -_PHI],
    [0.0, -1.0, -_PHI],
    [1.0, _PHI, 0.0],
    [-1.0, _PHI, 0.0],
    [1.0, -_PHI, 0.0],
    [-1.0, -_PHI, 0.0],
    [_PHI, 0.0, 1.0],
    [-_PHI, 0.0, 1.0],
    [_PHI, 0.0, -1.0],
    [-_PHI, 0.0, -1.0],
], dtype=np.float32) / np.float32(_ICO_NORM)


@njit
def _find_angular_bin(dx, dy, dz, normals):
    """Find the closest icosahedral face normal to the direction (dx, dy, dz)."""
    dist = np.sqrt(dx * dx + dy * dy + dz * dz)
    if dist < 1e-8:
        return 0
    nx, ny, nz = dx / dist, dy / dist, dz / dist
    best_bin = 0
    best_dot = np.float32(-2.0)
    for i in range(12):
        dot = nx * normals[i, 0] + ny * normals[i, 1] + nz * normals[i, 2]
        if dot > best_dot:
            best_dot = dot
            best_bin = i
    return best_bin


@njit
def _find_radial_bin(dist, shells):
    """Find which radial shell the distance falls into. Returns -1 if beyond outer shell."""
    for r in range(len(shells)):
        if dist <= shells[r]:
            return r
    return -1


@njit
def _desc_index(prop, angular, radial):
    return prop * N_ANGULAR * N_RADIAL + angular * N_RADIAL + radial


@njit
def compute_spectrophore_from_cf(cf_list, binding_site_grid, center,
                                  min_xyz, cell_width, normals, shells):
    """
    Compute spectrophore from NRGRank's cf_list (4D energy grid).

    Args:
        cf_list: 4D array [x, y, z, atom_type] from get_cf_list()
        binding_site_grid: Nx3 array of test dot coordinates
        center: 3-element array (binding site center)
        min_xyz: grid origin
        cell_width: cell width
        normals: 12x3 icosahedral normals
        shells: 3-element radial shell boundaries

    Returns:
        descriptor: 144-float spectrophore array
    """
    descriptor = np.zeros(DESCRIPTOR_SIZE, dtype=np.float32)
    counts = np.zeros(DESCRIPTOR_SIZE, dtype=np.float32)

    gs_x, gs_y, gs_z, n_types = cf_list.shape

    for i in range(len(binding_site_grid)):
        dx = binding_site_grid[i, 0] - center[0]
        dy = binding_site_grid[i, 1] - center[1]
        dz = binding_site_grid[i, 2] - center[2]
        dist = np.sqrt(dx * dx + dy * dy + dz * dz)

        radial_bin = _find_radial_bin(dist, shells)
        if radial_bin < 0:
            continue

        angular_bin = _find_angular_bin(dx, dy, dz, normals)

        # Get cf energy at this grid cell
        gi_x = int((binding_site_grid[i, 0] - min_xyz[0]) / cell_width)
        gi_y = int((binding_site_grid[i, 1] - min_xyz[1]) / cell_width)
        gi_z = int((binding_site_grid[i, 2] - min_xyz[2]) / cell_width)

        if not (0 <= gi_x < gs_x and 0 <= gi_y < gs_y and 0 <= gi_z < gs_z):
            continue

        # Sum energy across atom types for this cell
        e = np.float32(0.0)
        for t in range(n_types):
            e += cf_list[gi_x, gi_y, gi_z, t]
        e /= max(n_types, 1)

        # Property 0: Shape
        idx0 = _desc_index(0, angular_bin, radial_bin)
        descriptor[idx0] += 1.0
        counts[idx0] += 1.0

        # Property 1: Electrostatic/vdW
        idx1 = _desc_index(1, angular_bin, radial_bin)
        descriptor[idx1] += e
        counts[idx1] += 1.0

        # Property 2: Lipophilicity (negative energy = hydrophobic pocket)
        idx2 = _desc_index(2, angular_bin, radial_bin)
        if e < 0.0:
            descriptor[idx2] += -e
        counts[idx2] += 1.0

        # Property 3: H-bond capacity (positive energy at close range)
        idx3 = _desc_index(3, angular_bin, radial_bin)
        if e > 0.0 and dist < 4.0:
            descriptor[idx3] += e
        counts[idx3] += 1.0

    # Normalize properties 1-3
    start = N_ANGULAR * N_RADIAL
    for i in range(start, DESCRIPTOR_SIZE):
        if counts[i] > 0.0:
            descriptor[i] /= counts[i]

    return descriptor


@njit
def compute_spectrophore_from_ligand(atom_xyz, atom_types, n_atoms,
                                      center, normals, shells):
    """
    Compute spectrophore from ligand atom coordinates.

    Args:
        atom_xyz: Nx3 array of atom coordinates
        atom_types: N-element array of atom type integers
        n_atoms: number of atoms
        center: 3-element array (ligand centroid)
        normals: 12x3 icosahedral normals
        shells: 3-element radial shell boundaries

    Returns:
        descriptor: 144-float spectrophore array
    """
    descriptor = np.zeros(DESCRIPTOR_SIZE, dtype=np.float32)
    counts = np.zeros(DESCRIPTOR_SIZE, dtype=np.float32)

    for i in range(n_atoms):
        dx = atom_xyz[i, 0] - center[0]
        dy = atom_xyz[i, 1] - center[1]
        dz = atom_xyz[i, 2] - center[2]
        dist = np.sqrt(dx * dx + dy * dy + dz * dz)

        radial_bin = _find_radial_bin(dist, shells)
        if radial_bin < 0:
            continue

        angular_bin = _find_angular_bin(dx, dy, dz, normals)

        # Property 0: Shape
        descriptor[_desc_index(0, angular_bin, radial_bin)] += 1.0
        # Property 1: Size (use atom type as proxy for radius)
        descriptor[_desc_index(1, angular_bin, radial_bin)] += float(atom_types[i])
        # Property 2: Hydrophobicity (carbon-like types > 5 are typically hydrophobic)
        if atom_types[i] > 5:
            descriptor[_desc_index(2, angular_bin, radial_bin)] += 1.0
        # Property 3: Polarity (types <= 5 are typically polar: N, O, S)
        if atom_types[i] <= 5:
            descriptor[_desc_index(3, angular_bin, radial_bin)] += 1.0

        for p in range(N_PROPERTIES):
            counts[_desc_index(p, angular_bin, radial_bin)] += 1.0

    # Normalize properties 1-3
    start = N_ANGULAR * N_RADIAL
    for i in range(start, DESCRIPTOR_SIZE):
        if counts[i] > 0.0:
            descriptor[i] /= counts[i]

    return descriptor


@njit
def spectrophore_tanimoto(a, b):
    """Tanimoto similarity between two spectrophore descriptors."""
    dot_ab = np.float32(0.0)
    dot_aa = np.float32(0.0)
    dot_bb = np.float32(0.0)
    for i in range(DESCRIPTOR_SIZE):
        dot_ab += a[i] * b[i]
        dot_aa += a[i] * a[i]
        dot_bb += b[i] * b[i]
    denom = dot_aa + dot_bb - dot_ab
    if denom < 1e-10:
        return np.float32(1.0)
    return dot_ab / denom
