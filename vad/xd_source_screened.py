"""Input-only conservative XD source-screened holdout compilation.

This module has no video decoder, model, or temporal-reference reader.  It never
decides that an overlap candidate is harmless: every candidate component goes.
"""
from collections import defaultdict

INPUT_FIELDS = {"sample_id", "video_path", "frame_count", "width", "height", "source_split"}
ACTIVE_SPLITS = ("train", "val", "test")


def native_support(n):
    if isinstance(n, bool) or not isinstance(n, int) or n <= 16:
        raise ValueError("native count must permit a nonempty legacy view")
    legacy = 16 * ((n - 1) // 16)
    # NativeVideoWindowDataset: stride-eight starts plus one anchored tail.
    tail = max(0, n - 16)
    windows = tail // 8 + 1 + int(tail % 8 != 0)
    return {"native_frames": n, "legacy_frames": legacy, "windows_per_model": windows}


def _unique(rows, key, context):
    answer = {}
    for row in rows:
        value = row[key]
        if value in answer:
            raise ValueError(f"duplicate {context}: {value}")
        answer[value] = row
    return answer


def compile_holdout(assignments, inputs_by_split, group_records, candidates, proposal):
    """Replay origin/byte/RGB components, candidate union, and original subsets.

    Input ordering and complete six-field input dictionaries are preserved.
    Existing development quarantine is immutable and never reinstated.
    """
    assigned = _unique(assignments, "sample_id", "assignment")
    records = _unique(group_records, "sample_id", "group record")
    if set(assigned) != set(records):
        raise ValueError("assignment/group inventory mismatch")
    parent = {key: key for key in assigned}

    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def join(a, b):
        a, b = root(a), root(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    for field in ("source_origin", "sha256", "decoded_sha256"):
        first = {}
        for key, row in records.items():
            value = row.get(field)
            if value:
                if value in first:
                    join(key, first[value])
                else:
                    first[value] = key
    rebuilt = defaultdict(set)
    frozen = defaultdict(set)
    for key, row in assigned.items():
        rebuilt[root(key)].add(key)
        frozen[row["component_id"]].add(key)
        if row["source_origin"] != records[key]["source_origin"]:
            raise ValueError("source origin differs from frozen grouping input")
    if {frozenset(x) for x in rebuilt.values()} != {frozenset(x) for x in frozen.values()}:
        raise ValueError("frozen components differ from transitive origin/byte/RGB closure")

    pixels = {r["target"]["sample_id"] for r in candidates["pixel_verified_frame_candidates"]}
    exact = {r["target"]["sample_id"] for r in candidates["exact_sampled_native_gray"]}
    seeds = pixels | exact
    if not seeds or not seeds <= set(assigned):
        raise ValueError("unknown or empty candidate target IDs")
    for row in candidates["pixel_verified_frame_candidates"]:
        if row.get("pixel_verification", {}).get("passed") is not True:
            raise ValueError("pixel candidate is not fixed-rule verified")
    excluded_components = {assigned[key]["component_id"] for key in seeds}
    excluded = {key for key, row in assigned.items() if row["component_id"] in excluded_components}
    expected_sets = {
        "seed_target_ids": seeds,
        "seed_pixel_target_ids": pixels,
        "seed_exactgray_target_ids": exact,
        "component_ids": excluded_components,
        "component_expanded_parent_ids": excluded,
    }
    for field, actual in expected_sets.items():
        values = proposal[field]
        if len(values) != len(set(values)) or set(values) != actual:
            raise ValueError(f"proposal differs from replay: {field}")

    all_active = set()
    retained, support, exclusions, output_assignments = {}, {}, {}, []
    for split in ACTIVE_SPLITS:
        rows = inputs_by_split[split]
        indexed = _unique(rows, "sample_id", f"{split} input")
        expected = {key for key, row in assigned.items() if row["split"] == split}
        if set(indexed) != expected or all_active & set(indexed):
            raise ValueError("original input membership differs from assignments")
        all_active.update(indexed)
        for key, row in indexed.items():
            if set(row) != INPUT_FIELDS or row["video_path"] != assigned[key]["video_path"]:
                raise ValueError("unsafe input fields or inconsistent path")
            if row["source_split"] != split:
                raise ValueError("incorrect frozen native input split")
            native_support(row["frame_count"])
            for field in ("width", "height"):
                if isinstance(row[field], bool) or not isinstance(row[field], int) or row[field] <= 0:
                    raise ValueError("invalid native geometry")
        retained[split] = [dict(row) for row in rows if row["sample_id"] not in excluded]
        exclusions[split] = sorted(expected & excluded)
        if set(proposal["proposed_exclusions_by_current_assignment"][split]) != set(exclusions[split]):
            raise ValueError("proposal split exclusions differ")
        support[split] = {field: sum(native_support(row["frame_count"])[field] for row in retained[split])
                          for field in ("native_frames", "legacy_frames", "windows_per_model")}
        support[split]["parents"] = len(retained[split])
        support[split]["components"] = len({assigned[row["sample_id"]]["component_id"] for row in retained[split]})

    # Every original component is confined to one retained active partition.
    component_splits = defaultdict(set)
    for split, rows in retained.items():
        for row in rows:
            component_splits[assigned[row["sample_id"]]["component_id"]].add(split)
    if any(len(x) != 1 for x in component_splits.values()):
        raise ValueError("retained component straddles active partitions")
    for row in assignments:
        copy = dict(row)
        copy["original_split"] = row["split"]
        copy["source_screened_split"] = "excluded_source_candidate_component" if row["sample_id"] in excluded else row["split"]
        copy["source_overlap_candidate_component_excluded"] = row["sample_id"] in excluded
        copy["source_overlap_candidate_seed"] = row["sample_id"] in seeds
        copy["source_overlap_exclusion_reason"] = "all_fixed_rule_pixel_or_exact_native_gray_candidate_components" if row["sample_id"] in excluded else None
        output_assignments.append(copy)
    clusters = {row["sample_id"]: assigned[row["sample_id"]]["component_id"] for row in retained["test"]}
    return {
        "inputs": retained, "assignments": output_assignments, "support": support,
        "retained_test_clusters": dict(sorted(clusters.items())),
        "exclusion": {
            "criterion": "all fixed-rule pixel candidates union all exact-native-gray candidates; complete frozen origin/byte/fullRGB components across all local parents",
            "seed_pixel_target_ids": sorted(pixels), "seed_exactgray_target_ids": sorted(exact),
            "seed_target_ids": sorted(seeds), "excluded_component_ids": sorted(excluded_components),
            "excluded_raw_parent_ids": sorted(excluded), "excluded_active_ids_by_original_split": exclusions,
            "original_training_quarantine_preserved": True,
            "candidate_components_present_in_retained_inputs": 0,
            "false_positive_candidates_reinstated": 0,
            "all_original_components_rebuilt_from_origin_byte_complete_RGB": True,
            "all_retained_components_confined_to_one_active_partition": True,
            "original_800_test_benchmark_eligible": False,
            "recording_independence_established": False,
            "no_screening_false_negatives_claim_allowed": False,
        },
    }
