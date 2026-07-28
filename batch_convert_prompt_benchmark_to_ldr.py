"""Convert the 12 prompt-benchmark voxel models to interlocked LDraw models."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from voxel_to_lego import convert


ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = ROOT / "outputs" / "prompt_benchmark_voxels_v1"
OUTPUT_ROOT = ROOT / "outputs" / "prompt_benchmark_lego_ldr_v1"


def main() -> None:
    inputs = sorted(SOURCE_ROOT.glob("*/*/*.npz"))
    if len(inputs) != 12:
        raise SystemExit(f"Expected 12 NPZ inputs, found {len(inputs)}")

    rows: list[dict] = []
    for source in inputs:
        tier = source.parent.name
        if tier not in {"compact", "detailed"}:
            raise ValueError(f"Unexpected tier: {source.parent}")
        object_folder = source.parents[1].name
        object_name = source.stem.split("_", 1)[0]
        destination = OUTPUT_ROOT / object_folder / tier
        destination.mkdir(parents=True, exist_ok=True)
        stem = source.stem.replace("_voxels", "_lego")
        json_path = destination / f"{stem}.json"

        result = convert(
            source,
            json_path,
            vertical_axis="y",
            optimize_interlock=True,
            crop_to_bounds=True,
        )
        summary = result["summary"]
        digital = result["analysis"]["digitalFeasibility"]
        geometry = result["geometryPreservation"]
        rows.append(
            {
                "object": object_name,
                "tier": tier,
                "inputVoxelCount": summary["inputVoxelCount"],
                "brickCount": summary["brickCount"],
                "compressionRatio": summary["compressionRatio"],
                "brickTypes": summary["brickTypes"],
                "pieceKinds": summary["pieceKinds"],
                "exactInputCoverage": geometry["exactInputCoverage"],
                "addedVoxelCount": geometry["addedVoxelCount"],
                "removedVoxelCount": geometry["removedVoxelCount"],
                "supportColumnsAdded": geometry["supportColumnsAdded"],
                "digitalPassed": digital["passed"],
                "connectedToBase": digital["connectedToBase"],
                "requiresSubassembly": digital["requiresSubassembly"],
                "disconnectedBrickCount": len(digital["disconnectedBrickIds"]),
                "ldr": result["ldrawOutput"],
                "diagnosticJson": str(json_path.resolve()),
            }
        )
        print(
            f"{object_name}/{tier}: {summary['inputVoxelCount']} voxels -> "
            f"{summary['brickCount']} pieces; digital={digital['passed']}; "
            f"exact={geometry['exactInputCoverage']}"
        )

    tier_counts = {
        tier: sum(row["tier"] == tier for row in rows)
        for tier in ("compact", "detailed")
    }
    if tier_counts != {"compact": 6, "detailed": 6}:
        raise RuntimeError(f"Incorrect tier grouping: {tier_counts}")
    if not all(row["exactInputCoverage"] for row in rows):
        raise RuntimeError("At least one LDraw model does not preserve voxel coverage")
    if any(row["supportColumnsAdded"] for row in rows):
        raise RuntimeError("Support columns were unexpectedly added")

    report = {
        "sourceRoot": str(SOURCE_ROOT.resolve()),
        "outputRoot": str(OUTPUT_ROOT.resolve()),
        "modelCount": len(rows),
        "tiers": tier_counts,
        "policy": "large bricks first; upper/lower stud interlock; local three-plate seam repair; no support columns",
        "digitalPassedCount": sum(row["digitalPassed"] for row in rows),
        "realWorldValidated": False,
        "models": rows,
    }
    report_path = OUTPUT_ROOT / "conversion_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    archive = shutil.make_archive(
        str(ROOT / "outputs" / "prompt_benchmark_lego_ldr_v1"),
        "zip",
        OUTPUT_ROOT,
    )
    print(f"Report: {report_path}")
    print(f"Archive: {archive}")


if __name__ == "__main__":
    main()
