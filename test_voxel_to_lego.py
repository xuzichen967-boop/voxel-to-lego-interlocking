"""Deterministic tests for the voxel-to-brick prototype."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from voxel_to_lego import (
    Brick,
    analyse_layout,
    export_ldraw,
    load_voxels,
    repair_side_seams_with_plates,
    repair_voxels,
    select_interlocked_layout,
    tile_voxels,
)


def solid(shape: tuple[int, int, int]) -> np.ndarray:
    return np.ones(shape, dtype=bool)


class VoxelToLegoTests(unittest.TestCase):
    def test_side_only_seam_is_repaired_with_three_plate_courses(self) -> None:
        occupancy = np.zeros((2, 3, 1), dtype=bool)
        occupancy[0, 0, 0] = True
        occupancy[0, 1, 0] = True
        occupancy[1, 1, 0] = True
        occupancy[1, 2, 0] = True
        colors = np.zeros_like(occupancy, dtype=np.int32)
        bricks = [
            Brick("B1", 0, 0, 0, 1, 1, 0),
            Brick("B2", 0, 1, 0, 1, 1, 0),
            Brick("B3", 1, 1, 0, 1, 1, 0),
            Brick("B4", 1, 2, 0, 1, 1, 0),
        ]
        self.assertFalse(analyse_layout(bricks)["digitalFeasibility"]["passed"])

        repaired, info = repair_side_seams_with_plates(
            bricks, occupancy, colors
        )
        self.assertTrue(analyse_layout(repaired)["digitalFeasibility"]["passed"])
        self.assertEqual(info["splitVoxelLayers"], [1])
        self.assertTrue(any(brick.height_plates == 1 for brick in repaired))
        self.assertEqual(
            {cell for brick in repaired for cell in brick.cells},
            {tuple(item) for item in np.argwhere(occupancy)},
        )
        microcells = [cell for brick in repaired for cell in brick.microcells]
        self.assertEqual(len(microcells), len(set(microcells)))

    def test_exact_coverage_without_overlap(self) -> None:
        occupancy = solid((6, 3, 4))
        colors = np.zeros_like(occupancy, dtype=np.int32)
        bricks = tile_voxels(occupancy, colors)
        covered = [cell for brick in bricks for cell in brick.cells]
        expected = {tuple(item) for item in np.argwhere(occupancy)}
        self.assertEqual(set(covered), expected)
        self.assertEqual(len(covered), len(set(covered)))
        self.assertLess(len(bricks), len(expected))

    def test_solid_block_passes_proxy(self) -> None:
        occupancy = solid((4, 3, 4))
        colors = np.zeros_like(occupancy, dtype=np.int32)
        analysis = analyse_layout(tile_voxels(occupancy, colors))
        self.assertTrue(analysis["digitalFeasibility"]["passed"])
        self.assertTrue(analysis["proxyPhysics"]["passed"])
        self.assertFalse(analysis["realWorldValidated"])

    def test_floating_brick_fails(self) -> None:
        bricks = [
            Brick("B1", 0, 0, 0, 2, 2, 0),
            Brick("B2", 5, 2, 0, 1, 1, 0),
        ]
        analysis = analyse_layout(bricks)
        self.assertFalse(analysis["digitalFeasibility"]["passed"])
        self.assertIn("B2", analysis["digitalFeasibility"]["disconnectedBrickIds"])

    def test_hanging_piece_is_valid_via_upper_interlock(self) -> None:
        # B2 is connected to the structure only through B3 above it.  The final
        # graph is connected, but a strict bottom-up sequence cannot place B2.
        bricks = [
            Brick("B1", 0, 0, 0, 1, 1, 0),
            Brick("B2", 1, 1, 0, 1, 1, 0),
            Brick("B3", 0, 1, 0, 1, 1, 0),
            Brick("B4", 0, 2, 0, 2, 1, 0),
        ]
        analysis = analyse_layout(bricks)
        self.assertTrue(analysis["digitalFeasibility"]["connectedToBase"])
        self.assertTrue(analysis["digitalFeasibility"]["passed"])
        self.assertFalse(analysis["digitalFeasibility"]["simpleBottomUpBuildable"])
        self.assertTrue(analysis["digitalFeasibility"]["requiresSubassembly"])
        self.assertIn("B2", analysis["digitalFeasibility"]["subassemblyBrickIds"])

    def test_narrow_cantilever_is_rejected_by_proxy(self) -> None:
        bricks = [
            Brick("B1", 0, 0, 0, 1, 1, 0),
            Brick("B2", 0, 1, 0, 8, 1, 0),
        ]
        analysis = analyse_layout(bricks)
        self.assertTrue(analysis["digitalFeasibility"]["passed"])
        self.assertFalse(analysis["proxyPhysics"]["passed"])

    def test_colour_boundaries_are_preserved(self) -> None:
        occupancy = solid((4, 1, 1))
        colors = np.zeros_like(occupancy, dtype=np.int32)
        colors[2:, :, :] = 1
        bricks = tile_voxels(occupancy, colors)
        self.assertEqual(len(bricks), 2)
        self.assertEqual({brick.color for brick in bricks}, {0, 1})

    def test_z_up_source_is_normalized_to_internal_y_up(self) -> None:
        source = np.zeros((2, 3, 4), dtype=bool)
        source[1, 2, 1:4] = True
        with TemporaryDirectory() as folder:
            path = Path(folder) / "z_up.npz"
            np.savez_compressed(path, occupancy=source)
            occupancy, _ = load_voxels(path, vertical_axis="z")
        self.assertEqual(occupancy.shape, (2, 4, 3))
        # Original z=1..3 becomes vertical y=0..2 after base normalization.
        self.assertTrue(all(occupancy[1, y, 2] for y in range(3)))

    def test_largest_available_brick_is_preferred(self) -> None:
        occupancy = np.ones((2, 1, 10), dtype=bool)
        colors = np.zeros_like(occupancy, dtype=np.int32)
        bricks = tile_voxels(occupancy, colors)
        self.assertEqual(len(bricks), 1)
        self.assertEqual(bricks[0].type, "2x10")

    def test_interlock_search_never_adds_or_removes_voxels(self) -> None:
        occupancy = np.zeros((5, 3, 5), dtype=bool)
        occupancy[:, 0, 2] = True
        occupancy[1:4, 1, 2] = True
        occupancy[2, 2, 1:4] = True
        colors = np.zeros_like(occupancy, dtype=np.int32)
        bricks, _, selection = select_interlocked_layout(occupancy, colors)
        covered = {cell for brick in bricks for cell in brick.cells}
        expected = {tuple(item) for item in np.argwhere(occupancy)}
        self.assertEqual(covered, expected)
        self.assertEqual(selection["addedVoxelCount"], 0)
        self.assertEqual(selection["removedVoxelCount"], 0)

    def test_five_cell_line_is_repartitioned_to_connect_endpoint(self) -> None:
        occupancy = np.zeros((1, 2, 5), dtype=bool)
        occupancy[0, 0, 1:4] = True
        occupancy[0, 1, :] = True
        colors = np.zeros_like(occupancy, dtype=np.int32)
        bricks, analysis, selection = select_interlocked_layout(occupancy, colors)
        self.assertTrue(analysis["digitalFeasibility"]["connectedToBase"])
        top_types = sorted(brick.type for brick in bricks if brick.y == 1)
        self.assertEqual(top_types, ["1x2", "1x3"])
        self.assertEqual(selection["addedVoxelCount"], 0)

    def test_support_column_repair_is_hard_disabled(self) -> None:
        occupancy = np.ones((1, 1, 1), dtype=bool)
        colors = np.zeros_like(occupancy, dtype=np.int32)
        with self.assertRaisesRegex(RuntimeError, "Support-column repair is disabled"):
            repair_voxels(occupancy, colors)

    def test_ldraw_export_has_one_part_line_per_brick(self) -> None:
        bricks = [
            Brick("B1", 0, 0, 0, 2, 4, 6),
            Brick("B2", 2, 0, 0, 4, 2, 8),
        ]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "model.ldr"
            export_ldraw(bricks, path)
            lines = path.read_text(encoding="utf-8").splitlines()
        part_lines = [line for line in lines if line.startswith("1 ")]
        self.assertEqual(len(part_lines), len(bricks))
        self.assertTrue(all(line.endswith("3001.dat") for line in part_lines))
        # LDraw's standard 2x4 part is already long on x: width=4 uses the
        # identity matrix, while depth=4 requires a 90-degree rotation.
        self.assertIn(" 1 0 0 0 1 0 0 0 1 3001.dat", part_lines[1])
        self.assertIn(" 0 0 1 0 1 0 -1 0 0 3001.dat", part_lines[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
