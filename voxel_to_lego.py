"""Convert a coloured voxel grid into standard rectangular LEGO-like bricks.

This module deliberately separates digital feasibility from real-world validation.
The bundled connection parameters are dimensionless proxies.  They are useful for
ranking layouts and catching obvious failures, but they must be replaced with
measurements before ``real_world_validated`` can ever become true.

Coordinate convention: x/z are horizontal and y is vertical.  One voxel maps to
one stud by one stud by one standard-brick height.  A brick-height voxel may be
locally split into three plate layers when a side-only seam needs interlocking.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


DEFAULT_BRICK_SIZES = (
    (2, 10), (2, 8), (2, 6), (2, 4), (2, 3), (2, 2),
    (1, 10), (1, 8), (1, 6), (1, 4), (1, 3), (1, 2), (1, 1),
)

LDRAW_PARTS = {
    "1x1": "3005.dat",
    "1x2": "3004.dat",
    "1x3": "3622.dat",
    "1x4": "3010.dat",
    "1x6": "3009.dat",
    "1x8": "3008.dat",
    "1x10": "6111.dat",
    "2x2": "3003.dat",
    "2x3": "3002.dat",
    "2x4": "3001.dat",
    "2x6": "2456.dat",
    "2x8": "3007.dat",
    "2x10": "3006.dat",
}

LDRAW_PLATE_PARTS = {
    "1x1": "3024.dat",
    "1x2": "3023.dat",
    "1x3": "3623.dat",
    "1x4": "3710.dat",
    "1x6": "3666.dat",
    "1x8": "3460.dat",
    "1x10": "4477.dat",
    "2x2": "3022.dat",
    "2x3": "3021.dat",
    "2x4": "3020.dat",
    "2x6": "3795.dat",
    "2x8": "3034.dat",
    "2x10": "3832.dat",
}

# LDraw colour codes corresponding to mesh_to_colored_voxels.PALETTE order.
LDRAW_PALETTE_CODES = (15, 0, 71, 72, 4, 1, 14, 2, 25, 19, 70, 27)
REFERENCE_RGB = np.asarray(
    [
        (244, 244, 244), (27, 42, 52), (160, 165, 169), (108, 110, 104),
        (201, 26, 9), (0, 85, 191), (242, 205, 55), (35, 120, 65),
        (254, 138, 24), (228, 205, 158), (88, 42, 18), (187, 233, 11),
    ],
    dtype=float,
)


@dataclass(frozen=True)
class Brick:
    id: str
    x: int
    y: int
    z: int
    width: int
    depth: int
    color: int
    plate_offset: int = 0
    height_plates: int = 3

    @property
    def type(self) -> str:
        a, b = sorted((self.width, self.depth))
        shape = f"{a}x{b}"
        return f"plate {shape}" if self.height_plates == 1 else shape

    @property
    def shape_type(self) -> str:
        a, b = sorted((self.width, self.depth))
        return f"{a}x{b}"

    @property
    def bottom_plate(self) -> int:
        return self.y * 3 + self.plate_offset

    @property
    def cells(self) -> tuple[tuple[int, int, int], ...]:
        return tuple(
            (x, self.y, z)
            for x in range(self.x, self.x + self.width)
            for z in range(self.z, self.z + self.depth)
        )

    @property
    def microcells(self) -> tuple[tuple[int, int, int], ...]:
        return tuple(
            (x, plate_y, z)
            for x in range(self.x, self.x + self.width)
            for plate_y in range(self.bottom_plate, self.bottom_plate + self.height_plates)
            for z in range(self.z, self.z + self.depth)
        )

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.width / 2.0, self.z + self.depth / 2.0


@dataclass(frozen=True)
class ProxyPhysics:
    """Uncalibrated, dimensionless connection model.

    The values express relative capacity per engaged stud.  They intentionally
    carry no SI units, because publishing guessed forces would imply a level of
    real-world validation that this prototype does not have.
    """

    gravity_load_per_voxel: float = 1.0
    moment_capacity_per_stud: float = 2.5
    shear_capacity_per_stud: float = 4.0
    horizontal_disturbance_ratio: float = 0.15
    maximum_utilization: float = 1.0
    source: str = "UNCALIBRATED_PROXY_REPLACE_WITH_PHYSICAL_TESTS"


@dataclass(frozen=True)
class RepairConfig:
    max_added_fraction: float = 0.35
    max_iterations: int = 20
    max_bridge_span: int = 4
    supports_per_iteration: int = 12


def load_voxels(
    path: Path,
    vertical_axis: str = "y",
    crop_to_bounds: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        if "occupancy" in data:
            occupancy = np.asarray(data["occupancy"], dtype=bool)
        elif "coords" in data:
            coords = np.asarray(data["coords"], dtype=int)
            shape = tuple((coords.max(axis=0) + 1).tolist())
            occupancy = np.zeros(shape, dtype=bool)
            occupancy[tuple(coords.T)] = True
        else:
            raise ValueError("NPZ must contain 'occupancy' or 'coords'")

        colors = np.full(occupancy.shape, 16, dtype=np.int32)
        if "palette_ids" in data and "coords" in data:
            coords = np.asarray(data["coords"], dtype=int)
            colors[tuple(coords.T)] = np.asarray(data["palette_ids"], dtype=np.int32)
        elif "palette_grid" in data:
            colors = np.asarray(data["palette_grid"], dtype=np.int32)
        elif "color" in data:
            rgb = np.asarray(data["color"], dtype=np.int32).reshape(-1)
            if len(rgb) >= 3:
                encoded = int((rgb[0] << 16) | (rgb[1] << 8) | rgb[2])
                colors[occupancy] = encoded

    if occupancy.ndim != 3:
        raise ValueError(f"Expected a 3-D occupancy array, got {occupancy.shape}")
    if not occupancy.any():
        raise ValueError("Voxel model is empty")

    # Internally this module always uses x/y(vertical)/z.  Older benchmark
    # assets in this workspace use z-up, while the newer coloured generators
    # use y-up, so the source convention must be explicit.
    if vertical_axis == "z":
        occupancy = np.transpose(occupancy, (0, 2, 1))
        colors = np.transpose(colors, (0, 2, 1))
    elif vertical_axis == "x":
        occupancy = np.transpose(occupancy, (1, 0, 2))
        colors = np.transpose(colors, (1, 0, 2))
    elif vertical_axis != "y":
        raise ValueError("vertical_axis must be one of: x, y, z")

    # Place the lowest occupied layer on the baseplate while retaining x/z.
    min_y = int(np.argwhere(occupancy)[:, 1].min())
    if min_y:
        shifted = np.zeros_like(occupancy)
        shifted_colors = np.full_like(colors, 16)
        shifted[:, : occupancy.shape[1] - min_y, :] = occupancy[:, min_y:, :]
        shifted_colors[:, : colors.shape[1] - min_y, :] = colors[:, min_y:, :]
        occupancy, colors = shifted, shifted_colors
    if crop_to_bounds:
        occupied = np.argwhere(occupancy)
        minimum = occupied.min(axis=0)
        maximum = occupied.max(axis=0) + 1
        slices = tuple(slice(int(lo), int(hi)) for lo, hi in zip(minimum, maximum))
        occupancy = occupancy[slices].copy()
        colors = colors[slices].copy()
    return occupancy, colors


def _orientations(size: tuple[int, int], prefer_x: bool) -> list[tuple[int, int]]:
    a, b = size
    variants = [(b, a), (a, b)] if prefer_x else [(a, b), (b, a)]
    result: list[tuple[int, int]] = []
    for item in variants:
        if item not in result:
            result.append(item)
    return result


def _candidate_score(
    cells: set[tuple[int, int]],
    y: int,
    previous_owner: dict[tuple[int, int], str],
    future_contacts: int = 0,
    tied_orphan_cells: int = 0,
    color_mismatches: int = 0,
) -> tuple[float, int, int]:
    area = len(cells)
    supports = [previous_owner[cell] for cell in cells if cell in previous_owner]
    distinct_supports = len(set(supports))
    support_ratio = len(supports) / area if y else 1.0
    # Large pieces reduce count; bridging multiple lower bricks interlocks seams.
    # Some support is favoured, but overhangs are allowed and checked later.
    # Contacts above are as useful as contacts below: an upper brick may tie a
    # hanging lower brick back into the structure.  Area remains dominant so
    # the optimizer follows the requested largest-brick-first policy.
    return (
        tied_orphan_cells * 10000
        + area * 100
        + distinct_supports * 8
        + support_ratio * 3
        + future_contacts * 2
        - color_mismatches * 500,
        distinct_supports,
        len(supports) + future_contacts,
    )


def tile_voxels(
    occupancy: np.ndarray,
    colors: np.ndarray,
    sizes: Iterable[tuple[int, int]] = DEFAULT_BRICK_SIZES,
    phase: int = 0,
    scan_mode: int = 0,
) -> list[Brick]:
    bricks: list[Brick] = []
    previous_owner: dict[tuple[int, int], str] = {}
    next_id = 1

    occupied_coords = np.argwhere(occupancy)
    max_y = int(occupied_coords[:, 1].max())
    for y in range(max_y + 1):
        target = {(int(x), int(z)) for x, z in np.argwhere(occupancy[:, y, :])}
        unfilled = set(target)
        current_owner: dict[tuple[int, int], str] = {}
        prefer_x = (y + phase) % 2 == 0
        orphan_cells = {
            (x, z)
            for x, z in target
            if not (
                (y > 0 and occupancy[x, y - 1, z])
                or (y + 1 < occupancy.shape[1] and occupancy[x, y + 1, z])
            )
        }

        while unfilled:
            global_placement = scan_mode == 4
            remaining_orphans = unfilled & orphan_cells
            if global_placement and remaining_orphans:
                # Deal with cells that have no direct vertical mate before a
                # large rectangle consumes their potential anchor cell.
                anchor = min(remaining_orphans, key=lambda cell: (cell[1], cell[0]))
            elif global_placement:
                anchor = None
            else:
                anchor = min(
                    unfilled,
                    key=lambda cell: (
                        cell[1] if scan_mode < 2 else -cell[1],
                        cell[0] if scan_mode % 2 == 0 else -cell[0],
                    ),
                )
            if anchor is None:
                ax, az = next(iter(unfilled))
            else:
                ax, az = anchor
            anchor_color = int(colors[ax, y, az])
            candidates: list[
                tuple[tuple[float, int, int], int, int, int, int, int]
            ] = []

            for size in sizes:
                for width, depth in _orientations(size, prefer_x):
                    if global_placement and anchor is None:
                        xs = range(0, occupancy.shape[0] - width + 1)
                        zs = range(0, occupancy.shape[2] - depth + 1)
                    else:
                        xs = range(ax - width + 1, ax + 1)
                        zs = range(az - depth + 1, az + 1)
                    for x0 in xs:
                        for z0 in zs:
                            if x0 < 0 or z0 < 0:
                                continue
                            cells = {
                                (x, z)
                                for x in range(x0, x0 + width)
                                for z in range(z0, z0 + depth)
                            }
                            if (anchor is not None and anchor not in cells) or not cells.issubset(unfilled):
                                continue
                            cell_colors = [int(colors[x, y, z]) for x, z in cells]
                            future_contacts = (
                                sum(1 for x, z in cells if occupancy[x, y + 1, z])
                                if y + 1 < occupancy.shape[1]
                                else 0
                            )
                            vertical_contact_flags = [
                                (
                                    (y > 0 and occupancy[x, y - 1, z])
                                    or (
                                        y + 1 < occupancy.shape[1]
                                        and occupancy[x, y + 1, z]
                                    )
                                )
                                for x, z in cells
                            ]
                            tied_orphans = (
                                vertical_contact_flags.count(False)
                                if any(vertical_contact_flags)
                                else 0
                            )
                            orphan_colors = [
                                int(colors[x, y, z])
                                for x, z in cells
                                if (x, z) in orphan_cells
                            ]
                            color_pool = orphan_colors if tied_orphans and orphan_colors else cell_colors
                            candidate_color = Counter(color_pool).most_common(1)[0][0]
                            color_mismatches = sum(
                                value != candidate_color for value in cell_colors
                            )
                            score = _candidate_score(
                                cells,
                                y,
                                previous_owner,
                                future_contacts=future_contacts,
                                tied_orphan_cells=tied_orphans,
                                color_mismatches=color_mismatches,
                            )
                            candidates.append(
                                (score, x0, z0, width, depth, candidate_color)
                            )

            if not candidates:
                raise RuntimeError(f"No brick candidate for voxel {(ax, y, az)}")
            _, x0, z0, width, depth, selected_color = max(
                candidates,
                key=lambda item: (item[0], item[3] * item[4], -item[1], -item[2]),
            )
            brick = Brick(
                f"B{next_id}", x0, y, z0, width, depth, selected_color
            )
            next_id += 1
            bricks.append(brick)
            for x, _, z in brick.cells:
                unfilled.remove((x, z))
                current_owner[(x, z)] = brick.id
        previous_owner = current_owner
    return bricks


def _renumber_bricks(bricks: list[Brick]) -> list[Brick]:
    return [
        Brick(
            f"B{index}", b.x, b.y, b.z, b.width, b.depth, b.color,
            b.plate_offset, b.height_plates,
        )
        for index, b in enumerate(
            sorted(
                bricks,
                key=lambda item: (
                    item.bottom_plate, item.z, item.x, item.depth, item.width
                ),
            ),
            start=1,
        )
    ]


def tile_voxels_by_components(
    occupancy: np.ndarray,
    colors: np.ndarray,
    sizes: Iterable[tuple[int, int]] = DEFAULT_BRICK_SIZES,
) -> tuple[list[Brick], dict]:
    """Globally prefer bricks that join distinct vertical-contact components."""
    all_cells = {tuple(map(int, cell)) for cell in np.argwhere(occupancy)}
    parent = {cell: cell for cell in all_cells}

    def find(cell):
        while parent[cell] != cell:
            parent[cell] = parent[parent[cell]]
            cell = parent[cell]
        return cell

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for x, y, z in all_cells:
        above = (x, y + 1, z)
        if above in all_cells:
            union((x, y, z), above)

    unfilled = set(all_cells)
    bricks: list[Brick] = []
    component_joining_bricks = 0
    color_reassignments = 0
    unique_sizes = []
    for size in sizes:
        for oriented in _orientations(size, True):
            if oriented not in unique_sizes:
                unique_sizes.append(oriented)

    while unfilled:
        root_sizes = Counter(find(cell) for cell in all_cells)
        candidates = []
        seen = set()
        for anchor in unfilled:
            ax, ay, az = anchor
            for width, depth in unique_sizes:
                for x0 in range(ax - width + 1, ax + 1):
                    for z0 in range(az - depth + 1, az + 1):
                        key = (ay, x0, z0, width, depth)
                        if key in seen or x0 < 0 or z0 < 0:
                            continue
                        seen.add(key)
                        cells = {
                            (x, ay, z)
                            for x in range(x0, x0 + width)
                            for z in range(z0, z0 + depth)
                        }
                        if not cells.issubset(unfilled):
                            continue
                        roots = {find(cell) for cell in cells}
                        joins = len(roots) - 1
                        cell_colors = [int(colors[cell]) for cell in cells]
                        if joins:
                            smallest_root = min(roots, key=lambda root: root_sizes[root])
                            preferred = [
                                int(colors[cell]) for cell in cells if find(cell) == smallest_root
                            ]
                            brick_color = Counter(preferred).most_common(1)[0][0]
                        else:
                            brick_color = Counter(cell_colors).most_common(1)[0][0]
                        mismatches = sum(value != brick_color for value in cell_colors)
                        # Physical component joining first, then colour fidelity,
                        # then the largest available standard brick.
                        rank = (joins, -mismatches, len(cells))
                        candidates.append(
                            (rank, x0, ay, z0, width, depth, brick_color, cells, joins, mismatches)
                        )
        if not candidates:
            raise RuntimeError("Component tiler could not cover remaining voxels")
        (
            _, x0, y0, z0, width, depth, brick_color, cells, joins, mismatches
        ) = max(candidates, key=lambda item: (item[0], -item[2], -item[1], -item[3]))
        brick = Brick("tmp", x0, y0, z0, width, depth, brick_color)
        bricks.append(brick)
        component_joining_bricks += int(joins > 0)
        color_reassignments += mismatches
        first = next(iter(cells))
        for cell in cells:
            union(first, cell)
            unfilled.remove(cell)

    return _renumber_bricks(bricks), {
        "mode": "global_component_joining_largest_first",
        "componentJoiningBrickCount": component_joining_bricks,
        "colorReassignedVoxelCount": color_reassignments,
    }


def stitch_disconnected_components(
    bricks: list[Brick],
    occupancy: np.ndarray,
    colors: np.ndarray,
    physics: ProxyPhysics = ProxyPhysics(),
    max_steps: int = 40,
) -> tuple[list[Brick], dict]:
    """Retile straight occupied runs so one long brick joins two components.

    No voxel is added or removed.  Existing bricks intersecting a chosen run
    are split; the run becomes one standard long brick and remaining cells are
    temporarily represented by 1x1 bricks.  This models the LEGO technique of
    hanging detail from an upper/lower spanning element.
    """
    result = _renumber_bricks(bricks)
    allowed_lengths = {size[1] for size in DEFAULT_BRICK_SIZES if size[0] == 1}
    stitches = []

    for _ in range(max_steps):
        analysis = analyse_layout(result, physics)
        disconnected_ids = set(analysis["digitalFeasibility"]["disconnectedBrickIds"])
        if not disconnected_ids:
            break
        connected_ids = {brick.id for brick in result} - disconnected_ids
        by_id = {brick.id: brick for brick in result}
        best = None

        for loose_id in disconnected_ids:
            loose = by_id[loose_id]
            for fixed_id in connected_ids:
                fixed = by_id[fixed_id]
                if loose.y != fixed.y:
                    continue
                for lx, _, lz in loose.cells:
                    for fx, _, fz in fixed.cells:
                        if lx == fx:
                            lo, hi = sorted((lz, fz))
                            length = hi - lo + 1
                            if length not in allowed_lengths:
                                continue
                            path = {(lx, loose.y, z) for z in range(lo, hi + 1)}
                            width, depth, x0, z0 = 1, length, lx, lo
                        elif lz == fz:
                            lo, hi = sorted((lx, fx))
                            length = hi - lo + 1
                            if length not in allowed_lengths:
                                continue
                            path = {(x, loose.y, lz) for x in range(lo, hi + 1)}
                            width, depth, x0, z0 = length, 1, lo, lz
                        else:
                            continue
                        if not all(occupancy[x, y, z] for x, y, z in path):
                            continue
                        # Preserve the hanging feature's colour where possible.
                        bridge_color = loose.color
                        mismatches = sum(
                            int(colors[x, y, z]) != bridge_color for x, y, z in path
                        )
                        candidate = (
                            mismatches,
                            length,
                            path,
                            x0,
                            loose.y,
                            z0,
                            width,
                            depth,
                            bridge_color,
                            loose_id,
                            fixed_id,
                        )
                        if best is None or candidate[:2] < best[:2]:
                            best = candidate
        if best is None:
            break

        (
            mismatches, length, path, x0, y0, z0, width, depth,
            bridge_color, loose_id, fixed_id,
        ) = best
        retained: list[Brick] = []
        leftovers: list[tuple[int, int, int]] = []
        for brick in result:
            brick_cells = set(brick.cells)
            if brick_cells & path:
                leftovers.extend(sorted(brick_cells - path))
            else:
                retained.append(brick)
        for x, y, z in leftovers:
            retained.append(Brick("tmp", x, y, z, 1, 1, int(colors[x, y, z])))
        retained.append(Brick("tmp", x0, y0, z0, width, depth, bridge_color))
        result = _renumber_bricks(retained)
        stitches.append({
            "layer": y0,
            "length": length,
            "orientation": "x" if width > 1 else "z",
            "colorReassignedVoxelCount": mismatches,
            "joinedLooseBrick": loose_id,
            "joinedBaseComponentBrick": fixed_id,
        })

    final_analysis = analyse_layout(result, physics)
    return result, {
        "stitchCount": len(stitches),
        "stitches": stitches,
        "remainingDisconnectedBrickCount": len(
            final_analysis["digitalFeasibility"]["disconnectedBrickIds"]
        ),
    }


def tie_isolated_bricks_to_vertical_anchors(
    bricks: list[Brick],
    occupancy: np.ndarray,
    colors: np.ndarray,
    physics: ProxyPhysics = ProxyPhysics(),
    max_steps: int = 20,
) -> tuple[list[Brick], dict]:
    """Replace isolated 1x1 details with a straight brick ending at a stud anchor."""
    result = _renumber_bricks(bricks)
    allowed_lengths = sorted(
        {size[1] for size in DEFAULT_BRICK_SIZES if size[0] == 1}
    )
    accepted = []

    for _ in range(max_steps):
        before = analyse_layout(result, physics)
        disconnected = set(before["digitalFeasibility"]["disconnectedBrickIds"])
        before_cells = sum(len(b.cells) for b in result if b.id in disconnected)
        if not disconnected:
            break
        owner = {cell: b for b in result for cell in b.cells}
        best_trial = None

        for loose in result:
            if loose.id not in disconnected or len(loose.cells) != 1:
                continue
            lx, ly, lz = loose.cells[0]
            for length in allowed_lengths:
                for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    end = (lx + dx * (length - 1), ly, lz + dz * (length - 1))
                    ex, ey, ez = end
                    if end not in owner:
                        continue
                    if not (
                        (ey > 0 and occupancy[ex, ey - 1, ez])
                        or (ey + 1 < occupancy.shape[1] and occupancy[ex, ey + 1, ez])
                    ):
                        continue
                    path = {
                        (lx + dx * step, ly, lz + dz * step)
                        for step in range(length)
                    }
                    if not all(cell in owner for cell in path):
                        continue
                    affected = {owner[cell].id for cell in path}
                    retained = [b for b in result if b.id not in affected]
                    leftover_cells = set()
                    for brick in result:
                        if brick.id in affected:
                            leftover_cells.update(set(brick.cells) - path)
                    if leftover_cells:
                        leftover_occupancy = np.zeros_like(occupancy)
                        for cell in leftover_cells:
                            leftover_occupancy[cell] = True
                        retained.extend(
                            tile_voxels(
                                leftover_occupancy,
                                colors,
                                phase=0,
                                scan_mode=4,
                            )
                        )
                    x0 = min(cell[0] for cell in path)
                    z0 = min(cell[2] for cell in path)
                    width = length if dx else 1
                    depth = length if dz else 1
                    bridge_color = loose.color
                    retained.append(
                        Brick("tmp", x0, ly, z0, width, depth, bridge_color)
                    )
                    trial = _renumber_bricks(retained)
                    trial_analysis = analyse_layout(trial, physics)
                    trial_disconnected = set(
                        trial_analysis["digitalFeasibility"]["disconnectedBrickIds"]
                    )
                    after_cells = sum(
                        len(b.cells) for b in trial if b.id in trial_disconnected
                    )
                    if after_cells >= before_cells:
                        continue
                    mismatches = sum(int(colors[cell]) != bridge_color for cell in path)
                    key = (after_cells, mismatches, length, len(trial))
                    if best_trial is None or key < best_trial[0]:
                        best_trial = (key, trial, {
                            "layer": ly,
                            "length": length,
                            "orientation": "x" if dx else "z",
                            "colorReassignedVoxelCount": mismatches,
                            "disconnectedVoxelCountBefore": before_cells,
                            "disconnectedVoxelCountAfter": after_cells,
                        })
        if best_trial is None:
            break
        _, result, info = best_trial
        accepted.append(info)

    final = analyse_layout(result, physics)
    return result, {
        "acceptedTieCount": len(accepted),
        "ties": accepted,
        "remainingDisconnectedBrickCount": len(
            final["digitalFeasibility"]["disconnectedBrickIds"]
        ),
    }


def _stud_components(
    bricks: list[Brick],
) -> tuple[dict[str, str], dict[tuple[int, int, int], str]]:
    """Return stud-connected component ids using plate-height geometry."""
    parent = {brick.id: brick.id for brick in bricks}

    def find(item: str) -> str:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    owner: dict[tuple[int, int, int], str] = {}
    for brick in bricks:
        for cell in brick.microcells:
            if cell in owner:
                raise ValueError(f"Brick overlap at plate cell {cell}")
            owner[cell] = brick.id
    for (x, plate_y, z), upper_id in owner.items():
        lower_id = owner.get((x, plate_y - 1, z))
        if lower_id is not None and lower_id != upper_id:
            union(upper_id, lower_id)
    return {brick.id: find(brick.id) for brick in bricks}, owner


def repair_side_seams_with_plates(
    bricks: list[Brick],
    occupancy: np.ndarray,
    colors: np.ndarray,
    physics: ProxyPhysics = ProxyPhysics(),
) -> tuple[list[Brick], dict]:
    """Locally split side-only seams into three interlocked plate courses.

    The occupied voxel envelope is unchanged.  For each stud-disconnected
    component boundary, one horizontal 1x2 plate is forced across the boundary.
    The two other plate courses are tiled independently, so the bridge overlaps
    both sides vertically instead of acting as an unsupported cosmetic contact.
    """
    before = analyse_layout(bricks, physics)
    if before["digitalFeasibility"]["passed"]:
        return bricks, {
            "attempted": False,
            "reason": "layout_already_connected",
            "splitVoxelLayers": [],
            "forcedBridgePlateCount": 0,
            "remainingDisconnectedBrickCount": 0,
        }

    component_of, _ = _stud_components(bricks)
    voxel_owners: dict[tuple[int, int, int], set[str]] = defaultdict(set)
    for brick in bricks:
        for cell in brick.cells:
            voxel_owners[cell].add(brick.id)

    component_roots = sorted(set(component_of.values()))
    component_parent = {item: item for item in component_roots}

    def find_component(item: str) -> str:
        while component_parent[item] != item:
            component_parent[item] = component_parent[component_parent[item]]
            item = component_parent[item]
        return item

    def union_components(left: str, right: str) -> None:
        left_root, right_root = find_component(left), find_component(right)
        if left_root != right_root:
            component_parent[right_root] = left_root

    candidates = []
    occupied_cells = {tuple(map(int, cell)) for cell in np.argwhere(occupancy)}
    for x, y, z in sorted(occupied_cells, key=lambda cell: (cell[1], cell[2], cell[0])):
        for dx, dz in ((1, 0), (0, 1)):
            neighbour = (x + dx, y, z + dz)
            if neighbour not in occupied_cells:
                continue
            left_components = {
                component_of[item] for item in voxel_owners[(x, y, z)]
            }
            right_components = {
                component_of[item] for item in voxel_owners[neighbour]
            }
            for left in sorted(left_components):
                for right in sorted(right_components):
                    if left != right:
                        same_color = int(colors[x, y, z]) == int(colors[neighbour])
                        candidates.append(
                            (
                                0 if same_color else 1,
                                y,
                                (x, y, z),
                                neighbour,
                                left,
                                right,
                            )
                        )

    # Select a non-overlapping spanning set of component-boundary bridges.
    forced: dict[int, dict[int, list[tuple[tuple[int, int, int], tuple[int, int, int]]]]] = (
        defaultdict(lambda: defaultdict(list))
    )
    used: dict[tuple[int, int], set[tuple[int, int, int]]] = defaultdict(set)
    selected = []
    for _, y, left_cell, right_cell, left_component, right_component in sorted(candidates):
        if find_component(left_component) == find_component(right_component):
            continue
        chosen_offset = None
        for offset in (1, 0, 2):
            occupied_at_offset = used[(y, offset)]
            if left_cell not in occupied_at_offset and right_cell not in occupied_at_offset:
                chosen_offset = offset
                break
        if chosen_offset is None:
            continue
        forced[y][chosen_offset].append((left_cell, right_cell))
        used[(y, chosen_offset)].update((left_cell, right_cell))
        union_components(left_component, right_component)
        selected.append(
            {
                "voxelLayer": y,
                "plateOffset": chosen_offset,
                "cells": [left_cell, right_cell],
            }
        )

    split_layers = sorted(forced)
    if not split_layers:
        return bricks, {
            "attempted": True,
            "reason": "no_legal_side_seam_bridge_found",
            "splitVoxelLayers": [],
            "forcedBridgePlateCount": 0,
            "remainingDisconnectedBrickCount": len(
                before["digitalFeasibility"]["disconnectedBrickIds"]
            ),
        }

    repaired = [brick for brick in bricks if brick.y not in set(split_layers)]
    for y in split_layers:
        layer_target = occupancy[:, y, :]
        for offset in range(3):
            remaining = layer_target.copy()
            for left_cell, right_cell in forced[y].get(offset, []):
                lx, _, lz = left_cell
                rx, _, rz = right_cell
                x0, z0 = min(lx, rx), min(lz, rz)
                width = abs(rx - lx) + 1
                depth = abs(rz - lz) + 1
                pair_colors = [int(colors[left_cell]), int(colors[right_cell])]
                bridge_color = Counter(pair_colors).most_common(1)[0][0]
                repaired.append(
                    Brick(
                        "tmp", x0, y, z0, width, depth, bridge_color,
                        plate_offset=offset, height_plates=1,
                    )
                )
                remaining[lx, lz] = False
                remaining[rx, rz] = False

            if np.any(remaining):
                temporary_occupancy = remaining[:, np.newaxis, :]
                temporary_colors = colors[:, y : y + 1, :]
                tiled = tile_voxels(
                    temporary_occupancy,
                    temporary_colors,
                    phase=(y + offset) % 2,
                    scan_mode=4,
                )
                repaired.extend(
                    Brick(
                        "tmp", item.x, y, item.z, item.width, item.depth,
                        item.color, plate_offset=offset, height_plates=1,
                    )
                    for item in tiled
                )

    repaired = _renumber_bricks(repaired)
    after = analyse_layout(repaired, physics)
    return repaired, {
        "attempted": True,
        "reason": "local_three_course_plate_interlock",
        "splitVoxelLayers": split_layers,
        "forcedBridgePlateCount": len(selected),
        "forcedBridges": selected,
        "remainingDisconnectedBrickCount": len(
            after["digitalFeasibility"]["disconnectedBrickIds"]
        ),
    }


def select_interlocked_layout(
    occupancy: np.ndarray,
    colors: np.ndarray,
    physics: ProxyPhysics = ProxyPhysics(),
) -> tuple[list[Brick], dict, dict]:
    """Try alternating layer directions and scan orders, without adding voxels."""
    candidates = []
    for phase in (0, 1):
        for scan_mode in range(5):
            bricks = tile_voxels(
                occupancy, colors, phase=phase, scan_mode=scan_mode
            )
            analysis = analyse_layout(bricks, physics)
            digital = analysis["digitalFeasibility"]
            graph = analysis["connectionGraph"]
            color_mismatches = sum(
                int(colors[x, y, z]) != brick.color
                for brick in bricks
                for x, y, z in brick.cells
            )
            key = (
                len(digital["disconnectedBrickIds"]),
                color_mismatches,
                len(bricks),
                -graph["engagedStuds"],
                -graph["interlockRatio"],
            )
            candidates.append(
                (key, bricks, analysis, phase, scan_mode, color_mismatches, None)
            )

    if int(occupancy.sum()) <= 500:
        bricks, component_info = tile_voxels_by_components(occupancy, colors)
        bricks, isolated_tie_info = tie_isolated_bricks_to_vertical_anchors(
            bricks, occupancy, colors, physics
        )
        component_info["isolatedDetailTies"] = isolated_tie_info
        analysis = analyse_layout(bricks, physics)
        digital = analysis["digitalFeasibility"]
        graph = analysis["connectionGraph"]
        color_mismatches = component_info["colorReassignedVoxelCount"]
        key = (
            len(digital["disconnectedBrickIds"]),
            color_mismatches,
            len(bricks),
            -graph["engagedStuds"],
            -graph["interlockRatio"],
        )
        candidates.append(
            (key, bricks, analysis, -1, -1, color_mismatches, component_info)
        )
    key, bricks, analysis, phase, scan_mode, color_mismatches, stitch_info = min(
        candidates, key=lambda item: item[0]
    )
    # Re-tiling one split layer can expose another side-only seam in that same
    # layer (most often where a small, differently coloured detail meets the
    # body).  Repeat only while the disconnected count strictly improves.  A
    # bounded loop prevents oscillation between equally good plate layouts.
    plate_repair_passes = []
    for _ in range(8):
        before_count = len(
            analyse_layout(bricks, physics)["digitalFeasibility"][
                "disconnectedBrickIds"
            ]
        )
        if before_count == 0:
            break
        repaired, repair_info = repair_side_seams_with_plates(
            bricks, occupancy, colors, physics
        )
        after_count = len(
            analyse_layout(repaired, physics)["digitalFeasibility"][
                "disconnectedBrickIds"
            ]
        )
        plate_repair_passes.append(repair_info)
        if after_count >= before_count:
            break
        bricks = repaired

    analysis = analyse_layout(bricks, physics)
    if plate_repair_passes:
        plate_repair = {
            **plate_repair_passes[-1],
            "passCount": len(plate_repair_passes),
            "passes": plate_repair_passes,
            "remainingDisconnectedBrickCount": len(
                analysis["digitalFeasibility"]["disconnectedBrickIds"]
            ),
        }
    else:
        plate_repair = {
            "attempted": False,
            "reason": "layout_already_connected",
            "splitVoxelLayers": [],
            "forcedBridgePlateCount": 0,
            "remainingDisconnectedBrickCount": 0,
            "passCount": 0,
            "passes": [],
        }
    color_mismatches = sum(
        int(colors[x, y, z]) != brick.color
        for brick in bricks
        for x, y, z in brick.cells
    )
    selection = {
        "candidateCount": len(candidates),
        "selectedPhase": phase,
        "selectedScanMode": scan_mode,
        "selectedPlacementMode": (
            stitch_info["mode"]
            if phase == -1
            else ("global_largest_first" if scan_mode == 4 else "anchored_largest_first")
        ),
        "colorReassignedVoxelCount": color_mismatches,
        "componentJoining": stitch_info,
        "localPlateRepair": plate_repair,
        "selectionPriority": [
            "fewest disconnected bricks",
            "fewest color reassignments",
            "fewest bricks (largest pieces first)",
            "most engaged studs",
            "highest seam interlock ratio",
        ],
        "addedVoxelCount": 0,
        "removedVoxelCount": 0,
    }
    return bricks, analysis, selection


def _convex_hull(points: np.ndarray) -> np.ndarray:
    """Return a 2-D monotone-chain hull without adding a SciPy dependency."""
    unique = sorted({(float(x), float(y)) for x, y in points})
    if len(unique) <= 1:
        return np.asarray(unique, dtype=float)

    def cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for point in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper: list[tuple[float, float]] = []
    for point in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    return np.asarray(lower[:-1] + upper[:-1], dtype=float)


def _distance_outside_polygon(point: np.ndarray, polygon: np.ndarray) -> float:
    """Zero inside a convex polygon, otherwise distance to its nearest edge."""
    if len(polygon) == 0:
        return float("inf")
    if len(polygon) == 1:
        return float(np.linalg.norm(point - polygon[0]))
    signs = []
    distances = []
    for index, start in enumerate(polygon):
        end = polygon[(index + 1) % len(polygon)]
        edge = end - start
        rel = point - start
        signs.append(edge[0] * rel[1] - edge[1] * rel[0])
        projection = np.clip(np.dot(rel, edge) / max(np.dot(edge, edge), 1e-12), 0.0, 1.0)
        distances.append(float(np.linalg.norm(point - (start + projection * edge))))
    if all(value >= -1e-9 for value in signs) or all(value <= 1e-9 for value in signs):
        return 0.0
    return min(distances)


def analyse_layout(
    bricks: list[Brick],
    physics: ProxyPhysics = ProxyPhysics(),
) -> dict:
    by_id = {brick.id: brick for brick in bricks}
    owner: dict[tuple[int, int, int], str] = {}
    voxel_cells: set[tuple[int, int, int]] = set()
    for brick in bricks:
        voxel_cells.update(brick.cells)
        for cell in brick.microcells:
            if cell in owner:
                raise ValueError(f"Brick overlap at plate cell {cell}")
            owner[cell] = brick.id

    adjacency: dict[str, set[str]] = defaultdict(set)
    contacts: dict[tuple[str, str], int] = Counter()
    lower_supports: dict[str, set[str]] = defaultdict(set)
    for (x, plate_y, z), upper_id in owner.items():
        lower_id = owner.get((x, plate_y - 1, z))
        if lower_id and lower_id != upper_id:
            edge = tuple(sorted((upper_id, lower_id)))
            contacts[edge] += 1
            adjacency[upper_id].add(lower_id)
            adjacency[lower_id].add(upper_id)
            lower_supports[upper_id].add(lower_id)

    base_ids = {brick.id for brick in bricks if brick.bottom_plate == 0}
    reached = set(base_ids)
    queue = deque(base_ids)
    while queue:
        current = queue.popleft()
        for neighbour in adjacency[current]:
            if neighbour not in reached:
                reached.add(neighbour)
                queue.append(neighbour)

    disconnected = sorted(set(by_id) - reached)
    requires_subassembly = sorted(
        brick.id
        for brick in bricks
        if brick.bottom_plate > 0 and not lower_supports[brick.id]
    )

    # A seam is interlocked when one upper brick engages at least two lower bricks.
    upper_with_multiple_supports = sum(
        1 for brick in bricks if len(lower_supports[brick.id]) >= 2
    )
    eligible_upper = sum(
        1 for brick in bricks
        if brick.bottom_plate > 0 and lower_supports[brick.id]
    )
    interlock_ratio = upper_with_multiple_supports / eligible_upper if eligible_upper else 1.0

    # Cut-level proxy mechanics.  For each horizontal interface, test the whole
    # upper subassembly against gravity-induced overturning and a horizontal
    # disturbance.  This catches floating sections, narrow necks and cantilevers.
    cells = np.asarray(list(owner), dtype=float)
    max_plate_y = int(cells[:, 1].max())
    cuts: list[dict] = []
    worst_utilization = 0.0
    for cut_plate_y in range(1, max_plate_y + 1):
        upper = cells[cells[:, 1] >= cut_plate_y]
        if not len(upper):
            continue
        interface = np.asarray(
            [
                (x + 0.5, z + 0.5)
                for x, plate_y, z in owner
                if plate_y == cut_plate_y and (x, plate_y - 1, z) in owner
            ],
            dtype=float,
        )
        if not len(interface):
            utilization = float("inf")
            cut = {
                "plateLevel": cut_plate_y,
                "brickHeight": round(cut_plate_y / 3.0, 5),
                "engagedStuds": 0,
                "utilization": None,
                "status": "disconnected_interface",
            }
        else:
            center_of_mass = np.mean(upper[:, (0, 2)] + 0.5, axis=0)
            # Each engaged stud represents a square contact patch.  The convex
            # hull gives the no-tension support region for the cut interface.
            corners = np.asarray(
                [
                    (x + dx, z + dz)
                    for x, z in interface - 0.5
                    for dx, dz in ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
                ],
                dtype=float,
            )
            support_hull = _convex_hull(corners)
            outside_distance = _distance_outside_polygon(center_of_mass, support_hull)
            load = len(upper) / 3.0 * physics.gravity_load_per_voxel
            average_height = float(
                (np.mean(upper[:, 1] + 0.5) - cut_plate_y) / 3.0
            )
            gravity_moment = load * outside_distance
            disturbance_moment = load * physics.horizontal_disturbance_ratio * average_height
            moment_demand = gravity_moment + disturbance_moment
            moment_capacity = len(interface) * physics.moment_capacity_per_stud
            shear_demand = load * physics.horizontal_disturbance_ratio
            shear_capacity = len(interface) * physics.shear_capacity_per_stud
            utilization = max(
                moment_demand / max(moment_capacity, 1e-12),
                shear_demand / max(shear_capacity, 1e-12),
            )
            cut = {
                "plateLevel": cut_plate_y,
                "brickHeight": round(cut_plate_y / 3.0, 5),
                "engagedStuds": int(len(interface)),
                "upperVoxelEquivalent": round(len(upper) / 3.0, 5),
                "centerOutsideSupportStuds": round(outside_distance, 5),
                "averageLoadHeightBricks": round(average_height, 5),
                "utilization": round(float(utilization), 5),
                "status": "pass" if utilization <= physics.maximum_utilization else "fail",
            }
        cuts.append(cut)
        worst_utilization = max(worst_utilization, utilization)

    failed_cuts = [
        cut["plateLevel"] for cut in cuts if cut["status"] != "pass"
    ]
    # Final LEGO connectivity is bidirectional.  A brick without a lower
    # neighbour may legally hang from an upper brick; it only means a strict
    # layer-by-layer order is insufficient and a subassembly is required.
    topology_pass = not disconnected
    proxy_pass = topology_pass and not failed_cuts
    return {
        "digitalFeasibility": {
            "passed": topology_pass,
            "connectedToBase": not disconnected,
            "simpleBottomUpBuildable": not requires_subassembly,
            "requiresSubassembly": bool(requires_subassembly),
            "disconnectedBrickIds": disconnected,
            "subassemblyBrickIds": requires_subassembly,
        },
        "connectionGraph": {
            "brickNodes": len(bricks),
            "connectionEdges": len(contacts),
            "engagedStuds": int(sum(contacts.values())),
            "interlockedUpperBricks": upper_with_multiple_supports,
            "interlockRatio": round(interlock_ratio, 5),
        },
        "proxyPhysics": {
            "passed": proxy_pass,
            "worstUtilization": None if np.isinf(worst_utilization) else round(worst_utilization, 5),
            "failedCutLevels": failed_cuts,
            "parameters": asdict(physics),
            "cutChecks": cuts,
        },
        "realWorldValidated": False,
        "validationNotice": (
            "Digital proxy only. Calibrate connection wrench limits with physical "
            "pull, shear and torque tests before making a real-world safety claim."
        ),
    }


def _nearest_below(occupancy: np.ndarray, x: int, y: int, z: int) -> int | None:
    for lower_y in range(y - 1, -1, -1):
        if occupancy[x, lower_y, z]:
            return lower_y
    return None


def _add_support_column(
    occupancy: np.ndarray,
    colors: np.ndarray,
    x: int,
    y: int,
    z: int,
    color: int,
    remaining_budget: int,
) -> list[tuple[int, int, int]]:
    lower_y = _nearest_below(occupancy, x, y, z)
    start = 0 if lower_y is None else lower_y + 1
    required = [(x, fill_y, z) for fill_y in range(start, y) if not occupancy[x, fill_y, z]]
    if not required or len(required) > remaining_budget:
        return []
    for cell in required:
        occupancy[cell] = True
        colors[cell] = color
    return required


def _try_short_bridge(
    occupancy: np.ndarray,
    colors: np.ndarray,
    brick: Brick,
    max_span: int,
    remaining_budget: int,
) -> list[tuple[int, int, int]]:
    """Connect an unsupported brick to a supported cell using a straight run."""
    y = brick.y
    supported = {
        (x, z)
        for x, z in np.argwhere(occupancy[:, y, :])
        if occupancy[x, y - 1, z]
    }
    if not supported:
        return []
    best: tuple[int, list[tuple[int, int, int]]] | None = None
    for bx, _, bz in brick.cells:
        for sx, sz in supported:
            if bx != sx and bz != sz:
                continue
            distance = abs(bx - sx) + abs(bz - sz)
            if distance < 1 or distance > max_span:
                continue
            if bx == sx:
                lo, hi = sorted((bz, sz))
                path = [(bx, y, z) for z in range(lo, hi + 1)]
            else:
                lo, hi = sorted((bx, sx))
                path = [(x, y, bz) for x in range(lo, hi + 1)]
            additions = [cell for cell in path if not occupancy[cell]]
            if len(additions) > remaining_budget:
                continue
            candidate = (len(additions), additions)
            if best is None or candidate[0] < best[0]:
                best = candidate
    if best is None:
        return []
    for cell in best[1]:
        occupancy[cell] = True
        colors[cell] = brick.color
    return best[1]


def repair_voxels(
    occupancy: np.ndarray,
    colors: np.ndarray,
    physics: ProxyPhysics = ProxyPhysics(),
    config: RepairConfig = RepairConfig(),
) -> tuple[np.ndarray, np.ndarray, list[Brick], dict, dict]:
    """Repair assembly connectivity with bridges and conservative columns.

    The routine never removes target voxels.  Added geometry is capped relative
    to the original volume and recorded cell-by-cell for later visual review.
    """
    raise RuntimeError(
        "Support-column repair is disabled: LEGO layouts must be stabilized by "
        "upper/lower stud interlocking and subassemblies without inventing voxels."
    )
    repaired = occupancy.copy()
    repaired_colors = colors.copy()
    original_count = int(repaired.sum())
    budget = max(1, int(round(original_count * config.max_added_fraction)))
    additions: list[dict] = []
    stop_reason = "iteration_limit"

    for iteration in range(1, config.max_iterations + 1):
        bricks = tile_voxels(repaired, repaired_colors)
        analysis = analyse_layout(bricks, physics)
        unsupported_ids = analysis["digitalFeasibility"]["unsupportedDuringBottomUpAssembly"]
        if not unsupported_ids:
            if analysis["proxyPhysics"]["passed"]:
                stop_reason = "digital_and_proxy_repaired"
                break

            # The layout is buildable but a horizontal cut is too weak.  Add
            # columns under currently overhanging cells at the worst cut,
            # favouring positions that widen the existing support footprint.
            failed_checks = [
                item
                for item in analysis["proxyPhysics"]["cutChecks"]
                if item["status"] != "pass"
            ]
            finite_checks = [item for item in failed_checks if item["utilization"] is not None]
            worst = max(finite_checks, key=lambda item: item["utilization"], default=None)
            if worst is None:
                stop_reason = "proxy_has_disconnected_cut"
                break
            cut_y = int(worst["y"])
            interface = [
                (int(x), int(z))
                for x, z in np.argwhere(repaired[:, cut_y, :])
                if repaired[x, cut_y - 1, z]
            ]
            candidates = [
                (int(x), int(z))
                for x, z in np.argwhere(repaired[:, cut_y, :])
                if not repaired[x, cut_y - 1, z]
            ]
            if not candidates:
                stop_reason = "proxy_requires_shape_expansion"
                break
            if interface:
                support_center = np.mean(np.asarray(interface, dtype=float), axis=0)
                candidates.sort(
                    key=lambda cell: float(np.linalg.norm(np.asarray(cell) - support_center)),
                    reverse=True,
                )
            changed = False
            remaining = budget - len(additions)
            for x, z in candidates[: min(4, config.supports_per_iteration)]:
                if remaining <= 0:
                    break
                color = int(repaired_colors[x, cut_y, z])
                new_cells = _add_support_column(
                    repaired, repaired_colors, x, cut_y, z, color, remaining
                )
                if new_cells:
                    changed = True
                    additions.extend(
                        {
                            "x": cell_x,
                            "y": cell_y,
                            "z": cell_z,
                            "color": color,
                            "method": "physics_support_column",
                        }
                        for cell_x, cell_y, cell_z in new_cells
                    )
                    remaining = budget - len(additions)
            if len(additions) >= budget:
                stop_reason = "addition_budget_exhausted"
                break
            if not changed:
                stop_reason = "no_legal_physics_repair_found"
                break
            continue

        by_id = {brick.id: brick for brick in bricks}
        changed = False
        for brick_id in unsupported_ids[: config.supports_per_iteration]:
            brick = by_id[brick_id]
            remaining = budget - len(additions)
            if remaining <= 0:
                stop_reason = "addition_budget_exhausted"
                break

            new_cells = _try_short_bridge(
                repaired,
                repaired_colors,
                brick,
                config.max_bridge_span,
                remaining,
            )
            method = "short_bridge"
            if not new_cells:
                # Prefer the shortest column, then a location near brick centre.
                cx, cz = brick.center
                candidates = []
                for x, _, z in brick.cells:
                    below = _nearest_below(repaired, x, brick.y, z)
                    cost = brick.y if below is None else brick.y - below - 1
                    candidates.append((cost, abs(x + 0.5 - cx) + abs(z + 0.5 - cz), x, z))
                for _, _, x, z in sorted(candidates):
                    new_cells = _add_support_column(
                        repaired,
                        repaired_colors,
                        x,
                        brick.y,
                        z,
                        brick.color,
                        remaining,
                    )
                    if new_cells:
                        break
                method = "support_column"

            if new_cells:
                changed = True
                additions.extend(
                    {"x": x, "y": y, "z": z, "color": brick.color, "method": method}
                    for x, y, z in new_cells
                )
        if len(additions) >= budget:
            stop_reason = "addition_budget_exhausted"
            break
        if not changed:
            stop_reason = "no_legal_repair_found"
            break
    else:
        bricks = tile_voxels(repaired, repaired_colors)
        analysis = analyse_layout(bricks, physics)

    # Always recompute after the final mutation.
    bricks = tile_voxels(repaired, repaired_colors)
    analysis = analyse_layout(bricks, physics)
    if analysis["digitalFeasibility"]["passed"] and analysis["proxyPhysics"]["passed"]:
        stop_reason = "digital_and_proxy_repaired"
    elif analysis["digitalFeasibility"]["passed"] and stop_reason == "iteration_limit":
        stop_reason = "digital_repaired_proxy_iteration_limit"

    stats = {
        "attempted": True,
        "originalVoxelCount": original_count,
        "addedVoxelCount": len(additions),
        "addedFraction": round(len(additions) / original_count, 5),
        "additionBudget": budget,
        "stopReason": stop_reason,
        "digitalRepairSucceeded": analysis["digitalFeasibility"]["passed"],
        "proxyPhysicsPassed": analysis["proxyPhysics"]["passed"],
        "methodCounts": dict(sorted(Counter(item["method"] for item in additions).items())),
        "addedCells": additions,
    }
    return repaired, repaired_colors, bricks, analysis, stats


def _brick_json(brick: Brick) -> dict:
    result = asdict(brick)
    result["type"] = brick.type
    result["pieceKind"] = "plate" if brick.height_plates == 1 else "brick"
    result["plateY"] = brick.bottom_plate
    result["heightPlates"] = brick.height_plates
    result["cells"] = [dict(x=x, y=y, z=z) for x, y, z in brick.cells]
    return result


def _ldraw_color(value: int) -> int:
    if 0 <= value < len(LDRAW_PALETTE_CODES):
        return LDRAW_PALETTE_CODES[value]
    rgb = np.asarray(((value >> 16) & 255, (value >> 8) & 255, value & 255), dtype=float)
    index = int(np.argmin(np.sum((REFERENCE_RGB - rgb) ** 2, axis=1)))
    return LDRAW_PALETTE_CODES[index]


def export_ldraw(bricks: list[Brick], path: Path) -> None:
    """Write standard rectangular bricks and plates to an LDraw model file."""
    lines = [
        "0 Voxel-to-LEGO interlocked model",
        "0 Name: " + path.name,
        "0 Author: Codex voxel_to_lego prototype",
        "0 !LDRAW_ORG Model",
        "0 // Digital proxy result; not real-world physically certified.",
    ]
    for brick in sorted(bricks, key=lambda item: (item.bottom_plate, item.z, item.x)):
        part_catalogue = LDRAW_PLATE_PARTS if brick.height_plates == 1 else LDRAW_PARTS
        part = part_catalogue.get(brick.shape_type)
        if part is None:
            continue
        short, long = sorted((brick.width, brick.depth))
        # Official LDraw rectangular bricks use their long direction on x.
        # For example, 3001.dat spans x=±40 and z=±20 (Brick 2 x 4).
        if brick.width == long and brick.depth == short:
            matrix = "1 0 0 0 1 0 0 0 1"
        else:
            matrix = "0 0 1 0 1 0 -1 0 0"
        x = (brick.x + brick.width / 2.0) * 20
        y = -(brick.bottom_plate + brick.height_plates) * 8
        z = (brick.z + brick.depth / 2.0) * 20
        lines.append(
            f"1 {_ldraw_color(brick.color)} {x:g} {y:g} {z:g} {matrix} {part}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def convert(
    input_path: Path,
    output_path: Path,
    vertical_axis: str = "y",
    optimize_interlock: bool = True,
    crop_to_bounds: bool = False,
) -> dict:
    occupancy, colors = load_voxels(
        input_path,
        vertical_axis=vertical_axis,
        crop_to_bounds=crop_to_bounds,
    )
    original_bricks = tile_voxels(occupancy, colors)
    original_analysis = analyse_layout(original_bricks)
    if optimize_interlock:
        bricks, analysis, layout_selection = select_interlocked_layout(occupancy, colors)
    else:
        bricks, analysis, layout_selection = original_bricks, original_analysis, {
            "candidateCount": 1,
            "addedVoxelCount": 0,
            "removedVoxelCount": 0,
        }
    result = {
        "input": str(input_path.resolve()),
        "mapping": {
            "horizontalVoxel": "1 stud",
            "verticalVoxel": "1 standard brick height (locally 3 plates)",
            "sourceVerticalAxis": vertical_axis,
            "internalVerticalAxis": "y",
            "lowestOccupiedLayerShiftedToBase": True,
            "emptyBoundsCropped": crop_to_bounds,
        },
        "summary": {
            "inputVoxelCount": int(occupancy.sum()),
            "originalVoxelCount": int(
                len({cell for brick in original_bricks for cell in brick.cells})
            ),
            "brickCount": len(bricks),
            "compressionRatio": round(float(occupancy.sum()) / len(bricks), 5),
            "brickTypes": dict(sorted(Counter(brick.type for brick in bricks).items())),
            "pieceKinds": dict(
                sorted(
                    Counter(
                        "plate" if brick.height_plates == 1 else "brick"
                        for brick in bricks
                    ).items()
                )
            ),
        },
        "bricks": [_brick_json(brick) for brick in bricks],
        "originalAnalysis": original_analysis,
        "analysis": analysis,
        "layoutOptimization": layout_selection,
        "geometryPreservation": {
            "addedVoxelCount": 0,
            "removedVoxelCount": 0,
            "exactInputCoverage": (
                {cell for brick in bricks for cell in brick.cells}
                == {tuple(map(int, cell)) for cell in np.argwhere(occupancy)}
            ),
            "supportColumnsAdded": False,
            "plateSubdivisionChangesEnvelope": False,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ldraw_path = output_path.with_suffix(".ldr")
    export_ldraw(bricks, ldraw_path)
    result["ldrawOutput"] = str(ldraw_path.resolve())
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Input NPZ containing occupancy/coords")
    parser.add_argument("-o", "--output", type=Path, help="Output layout JSON")
    parser.add_argument(
        "--vertical-axis",
        choices=("x", "y", "z"),
        default="y",
        help="Vertical axis in the source NPZ (default: y)",
    )
    parser.add_argument(
        "--crop-to-bounds",
        action="store_true",
        help="Remove empty array borders before layout search",
    )
    parser.add_argument(
        "--no-layout-search",
        action="store_true",
        help="Disable the eight-candidate interlocking layout search",
    )
    args = parser.parse_args()
    output = args.output or args.input.with_name(args.input.stem + "_lego.json")
    result = convert(
        args.input,
        output,
        vertical_axis=args.vertical_axis,
        optimize_interlock=not args.no_layout_search,
        crop_to_bounds=args.crop_to_bounds,
    )
    print(json.dumps({"output": str(output), **result["summary"], "analysis": result["analysis"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
