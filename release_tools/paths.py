from pathlib import Path

_checkout=Path(__file__).resolve().parents[1]
PROJECT=_checkout if (_checkout/'data_specs/ucf_aligned_v1').is_dir() else Path(__file__).resolve().parent/'resources'
