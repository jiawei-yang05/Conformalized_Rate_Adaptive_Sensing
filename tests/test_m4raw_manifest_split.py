from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MRI_SCRIPT_ROOT = PROJECT_ROOT / "scripts" / "mri"
if str(MRI_SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(MRI_SCRIPT_ROOT))

from prepare_m4raw_label_manifest import apply_assignments, stratified_study_assignments


def test_t101_exact_study_split_is_deterministic() -> None:
    rows = [
        {
            "study_id": f"2026{index:04d}",
            "official_split": "official_train" if index < 126 else "official_val",
        }
        for index in range(158)
    ]
    kwargs = {
        "seed": 20260723,
        "train_studies": 72,
        "calibration_studies": 30,
        "test_studies": 56,
    }
    first = stratified_study_assignments(rows, **kwargs)
    second = stratified_study_assignments(rows, **kwargs)

    assert first == second
    assert Counter(first.values()) == {"train": 72, "calibration": 30, "test": 56}
    assert len(first) == 158

    slices = [
        {"study_id": study_id, "slice_index": slice_index, "split": "legacy"}
        for study_id in first
        for slice_index in range(18)
    ]
    assigned_slices = apply_assignments(slices, first)
    for study_id, split in first.items():
        study_rows = [row for row in assigned_slices if row["study_id"] == study_id]
        assert len(study_rows) == 18
        assert {row["split"] for row in study_rows} == {split}


if __name__ == "__main__":
    test_t101_exact_study_split_is_deterministic()
    print("m4raw manifest split ok")
