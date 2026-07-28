"""Export a voxel_to_lego JSON layout as a coloured OBJ/MTL model."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


PALETTE = (
    (244, 244, 244), (27, 42, 52), (160, 165, 169), (108, 110, 104),
    (201, 26, 9), (0, 85, 191), (242, 205, 55), (35, 120, 65),
    (254, 138, 24), (228, 205, 158), (88, 42, 18), (187, 233, 11),
)
BRICK_HEIGHT = 1.2
PLATE_HEIGHT = BRICK_HEIGHT / 3.0
STUD_HEIGHT = 0.22
STUD_RADIUS = 0.24
STUD_SIDES = 16


def color_rgb(value: int) -> tuple[int, int, int]:
    if 0 <= value < len(PALETTE):
        return PALETTE[value]
    return (value >> 16 & 255, value >> 8 & 255, value & 255)


def add_box(vertices, faces, x0, y0, z0, x1, y1, z1) -> None:
    start = len(vertices) + 1
    vertices.extend([
        (x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1),
        (x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1),
    ])
    faces.extend([
        (start, start + 3, start + 2, start + 1),
        (start + 4, start + 5, start + 6, start + 7),
        (start, start + 1, start + 5, start + 4),
        (start + 1, start + 2, start + 6, start + 5),
        (start + 2, start + 3, start + 7, start + 6),
        (start + 3, start, start + 4, start + 7),
    ])


def add_stud(vertices, faces, cx, y0, cz) -> None:
    start = len(vertices) + 1
    for y in (y0, y0 + STUD_HEIGHT):
        for index in range(STUD_SIDES):
            angle = math.tau * index / STUD_SIDES
            vertices.append((cx + STUD_RADIUS * math.cos(angle), y, cz + STUD_RADIUS * math.sin(angle)))
    faces.append(tuple(start + index for index in reversed(range(STUD_SIDES))))
    faces.append(tuple(start + STUD_SIDES + index for index in range(STUD_SIDES)))
    for index in range(STUD_SIDES):
        nxt = (index + 1) % STUD_SIDES
        faces.append((start + index, start + nxt, start + STUD_SIDES + nxt, start + STUD_SIDES + index))


def export(source: Path, output: Path) -> tuple[Path, Path]:
    data = json.loads(source.read_text(encoding="utf-8"))
    bricks = data["bricks"]
    occupied = {
        (cell["x"], plate_y, cell["z"])
        for brick in bricks
        for cell in brick["cells"]
        for plate_y in range(
            int(brick.get("plateY", int(brick["y"]) * 3)),
            int(brick.get("plateY", int(brick["y"]) * 3))
            + int(brick.get("heightPlates", 3)),
        )
    }
    colors = sorted({int(brick["color"]) for brick in bricks})
    mtl = output.with_suffix(".mtl")

    mtl_lines = []
    for value in colors:
        r, g, b = color_rgb(value)
        mtl_lines.extend([
            f"newmtl color_{value}",
            f"Kd {r / 255:.6f} {g / 255:.6f} {b / 255:.6f}",
            "Ka 0.080000 0.080000 0.080000",
            "Ks 0.180000 0.180000 0.180000",
            "Ns 42.000000",
            "illum 2",
            "",
        ])
    mtl.write_text("\n".join(mtl_lines), encoding="utf-8")

    lines = [f"mtllib {mtl.name}", f"o {output.stem}"]
    vertex_offset = 0
    for index, brick in enumerate(bricks, start=1):
        vertices, faces = [], []
        x0, z0 = float(brick["x"]), float(brick["z"])
        plate_y = int(brick.get("plateY", int(brick["y"]) * 3))
        height_plates = int(brick.get("heightPlates", 3))
        y0 = plate_y * PLATE_HEIGHT
        piece_height = height_plates * PLATE_HEIGHT
        add_box(
            vertices, faces, x0, y0, z0,
            x0 + brick["width"], y0 + piece_height, z0 + brick["depth"],
        )
        for cell in brick["cells"]:
            if (cell["x"], plate_y + height_plates, cell["z"]) not in occupied:
                add_stud(
                    vertices, faces, cell["x"] + 0.5,
                    y0 + piece_height, cell["z"] + 0.5,
                )
        lines.extend((f"g brick_{index}_{brick['type']}", f"usemtl color_{int(brick['color'])}"))
        lines.extend(f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in vertices)
        lines.extend("f " + " ".join(str(vertex_offset + item) for item in face) for face in faces)
        vertex_offset += len(vertices)

    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output, mtl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.source.with_suffix(".obj")
    output.parent.mkdir(parents=True, exist_ok=True)
    for path in export(args.source, output):
        print(path)


if __name__ == "__main__":
    main()
