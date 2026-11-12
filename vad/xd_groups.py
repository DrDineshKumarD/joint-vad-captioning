"""Metadata-only XD-Violence grouping and a fixed, source-disjoint holdout.

The exact filename prefix before ``__#`` is an origin *key*, not proof of
recording independence. Different aliases, partial footage reuse, and distinct
encodings are not detected unless the caller supplies an equal content hash.
No video, annotation, frame target, prediction, or model is read by this module.
Test filename suffixes are checked syntactically, never converted to weak labels.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from fractions import Fraction
import hashlib
from itertools import permutations
from math import isfinite, lcm
import re


ANOMALY_CODES = ("B1", "B2", "B4", "B5", "B6", "G")
TRAINING_CODES = ("A",) + ANOMALY_CODES
_VALID_SUFFIXES = {"A"}
for _length in (1, 2, 3):
    for _codes in permutations(ANOMALY_CODES, _length):
        if _length == 1:
            _VALID_SUFFIXES.add(_codes[0])
        _VALID_SUFFIXES.add("-".join(_codes + ("0",) * (3 - _length)))
_SEGMENT = re.compile(r"(?:[0-9]+|[0-9]{1,2}-[0-5][0-9]-[0-5][0-9]_[0-9]{1,2}-[0-5][0-9]-[0-5][0-9])\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_REQUIRED = frozenset({"sample_id", "filename", "official_split", "sha256"})
_OPTIONAL = frozenset({"decoded_sha256"})
OPTIMIZATION_SPEC = {
    "version": "xd_origin_components_exact_integer_single_flip_v1",
    "grouping": ["exact_source_origin", "exact_sha256", "optional_exact_decoded_sha256"],
    "objective": "equal-weight sum of squared per-dimension validation-fraction deviations",
    "objective_formula": "sum_d ((v_d-(p/q)*t_d)^2 / t_d^2), fraction=p/q, active t_d>0",
    "dimensions": ["clips", "normal", "anomaly", "B1", "B2", "B4", "B5", "B6", "G"],
    "initialization": "lowest-objective feasible singleton, otherwise lowest-objective feasible normal-only/anomaly-only pair",
    "step": "lowest-objective feasible one-component add/remove; stop at no strict improvement",
    "ties": "ascending SHA256(seed + NUL + sorted component member IDs), then component ID",
    "constraints": "normal and anomaly each present in both train and validation",
    "optimality": "deterministic one-component local optimum, not a global optimum claim",
    "data_used": "official training filename weak labels only; no test weak-label parsing or target values",
}


def _filename_parts(name):
    if (not isinstance(name, str) or not name or name != name.strip()
            or any(ord(char) < 32 for char in name) or "/" in name or "\\" in name
            or not name.endswith(".mp4") or name.count("__#") != 1):
        raise ValueError("Expected an XD basename with one '__#' and lowercase '.mp4'.")
    origin, tail = name[:-4].split("__#")
    if not origin.strip() or tail.count("_label_") != 1:
        raise ValueError("XD origin must be nonempty and the segment must have one label suffix.")
    segment, suffix = tail.split("_label_")
    if not _SEGMENT.fullmatch(segment) or suffix not in _VALID_SUFFIXES:
        raise ValueError("Malformed XD segment or unsupported weak-label suffix syntax.")
    if "_" in segment:
        first, last = (tuple(int(x) for x in token.split("-")) for token in segment.split("_"))
        if first >= last:
            raise ValueError("Filename timecode segment must have increasing bounds.")
    return origin, suffix


def source_origin(name):
    """Return the exact, case-sensitive filename prefix, without alias guessing.

    The suffix is only checked against permitted filename syntax. This function
    does not produce a label, frame target, or action-presence inference.
    """
    return _filename_parts(name)[0]


def parse_training_label(name):
    """Canonical tuple of supported nonzero *training* filename class codes.

    A is normal. B1/B2/B4/B5/B6/G are weak anomaly categories. Nonzero codes may
    occur in any order, with trailing zero padding to three slots. A and the
    observed unpadded single anomaly codes are accepted; unknown, repeated,
    mixed-normal, or internally zero-padded codes fail closed.
    """
    suffix = _filename_parts(name)[1]
    present = set(suffix.split("-")) - {"0"}
    return tuple(code for code in TRAINING_CODES if code in present)


def validate_records(records, *, expected_official_train_count=None, expected_official_test_count=None):
    """Copy a strict safe metadata schema; reject targets and duplicate membership.

    Required keys: sample_id, filename, official_split ('train'/'test'), sha256.
    Optional decoded_sha256 is a caller-audited complete decoded-content digest,
    whose decoder/geometry/sequence hashing protocol must be pinned externally.
    Hash values are validated, not computed here. Current-byte verification is
    the caller's responsibility. Test labels are never returned or tallied.
    """
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise ValueError("records must be a sequence of safe metadata mappings.")
    seen_ids, seen_names, result = set(), set(), []
    for original in records:
        if (not isinstance(original, Mapping) or _REQUIRED - set(original)
                or set(original) - (_REQUIRED | _OPTIONAL)):
            raise ValueError("Invalid XD metadata fields; labels and references are forbidden.")
        sample_id = original["sample_id"]
        if (not isinstance(sample_id, str) or not sample_id.strip()
                or any(ord(char) < 32 for char in sample_id) or sample_id in seen_ids):
            raise ValueError("sample_id must be a unique nonempty string without control characters.")
        name = original["filename"]
        origin = source_origin(name)
        if name in seen_names:
            raise ValueError("A filename may belong to only one official member, including across splits.")
        if original["official_split"] not in ("train", "test"):
            raise ValueError("official_split must be exactly train or test.")
        for key in ("sha256", "decoded_sha256"):
            if key in original and (not isinstance(original[key], str) or not _SHA256.fullmatch(original[key])):
                raise ValueError(f"{key} must be a lowercase 64-character SHA-256 digest.")
        row = dict(original)
        row["source_origin"] = origin
        if row["official_split"] == "train":
            row["training_weak_codes"] = list(parse_training_label(name))
        seen_ids.add(sample_id)
        seen_names.add(name)
        result.append(row)
    counts = Counter(row["official_split"] for row in result)
    for split, expected in (("train", expected_official_train_count), ("test", expected_official_test_count)):
        if expected is not None:
            if type(expected) is not int or expected < 0 or counts[split] != expected:
                raise ValueError(f"Official {split} membership count differs from the declared nonnegative integer count.")
    return sorted(result, key=lambda row: row["sample_id"])


def _components(records):
    parent = list(range(len(records)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    links = []
    for field in ("source_origin", "sha256", "decoded_sha256"):
        seen = {}
        for index, row in enumerate(records):
            if field not in row:
                continue
            value = row[field]
            if value in seen:
                previous = seen[value]
                left, right = find(previous), find(index)
                if left != right:
                    parent[max(left, right)] = min(left, right)
                links.append({"field": field, "value": value,
                              "sample_ids": [records[previous]["sample_id"], row["sample_id"]]})
            else:
                seen[value] = index
    grouped = defaultdict(list)
    for index, row in enumerate(records):
        grouped[find(index)].append(row)
    components = []
    for members in grouped.values():
        ids = sorted(row["sample_id"] for row in members)
        component_id = "xdg-" + hashlib.sha256("\0".join(ids).encode()).hexdigest()
        components.append({"component_id": component_id, "sample_ids": ids,
                           "source_origins": sorted({row["source_origin"] for row in members}),
                           "official_train_ids": [row["sample_id"] for row in members if row["official_split"] == "train"],
                           "official_test_ids": [row["sample_id"] for row in members if row["official_split"] == "test"]})
    return sorted(components, key=lambda group: group["component_id"]), links


def _counts(rows):
    codes = Counter(code for row in rows for code in row["training_weak_codes"])
    normal = codes["A"]
    return {"clips": len(rows), "normal": normal, "anomaly": len(rows) - normal,
            **{code: codes[code] for code in ANOMALY_CODES}}


def _seed_key(seed, component):
    payload = str(seed) + "\0" + "\0".join(component["sample_ids"])
    return hashlib.sha256(payload.encode()).hexdigest(), component["component_id"]


def _partition(components, by_id, seed, fraction):
    ordered = sorted(components, key=lambda group: _seed_key(seed, group))
    dimensions = OPTIMIZATION_SPEC["dimensions"]
    counts = [_counts([by_id[key] for key in group["sample_ids"]]) for group in ordered]
    vectors = [tuple(count[dim] for dim in dimensions) for count in counts]
    total = tuple(sum(vector[d] for vector in vectors) for d in range(len(dimensions)))
    class_groups = {name: sum(vector[d] > 0 for vector in vectors)
                    for name, d in (("normal", 1), ("anomaly", 2))}
    if len(ordered) < 2 or min(class_groups.values()) < 2:
        raise ValueError("Insufficient source-disjoint components for both weak classes in train and validation: "
                         f"components={len(ordered)}, class_component_counts={class_groups}.")
    active = [d for d, value in enumerate(total) if value]
    scale = lcm(*(total[d] ** 2 for d in active))
    weights = tuple(scale // (value * value) if value else 0 for value in total)
    p, q = fraction.numerator, fraction.denominator

    def score(vector):
        return sum(weights[d] * (q * vector[d] - p * total[d]) ** 2 for d in active)

    def feasible(vector):
        return 0 < vector[1] < total[1] and 0 < vector[2] < total[2]

    # Feasibility needs at most a mixed singleton or one normal-only and one
    # anomaly-only component. A singleton is preferred as specified, then the
    # full objective and deterministic seed order settle ties.
    best_initial = None

    def consider(vector, indices):
        nonlocal best_initial
        if feasible(vector):
            candidate = (score(vector), indices, vector)
            if best_initial is None or candidate[:2] < best_initial[:2]:
                best_initial = candidate

    for index, vector in enumerate(vectors):
        consider(vector, (index,))
    if best_initial is None:
        normal_only = [i for i, vector in enumerate(vectors) if vector[1] and not vector[2]]
        anomaly_only = [i for i, vector in enumerate(vectors) if vector[2] and not vector[1]]
        for left in normal_only:
            for right in anomaly_only:
                vector = tuple(a + b for a, b in zip(vectors[left], vectors[right]))
                consider(vector, tuple(sorted((left, right))))
    if best_initial is None:
        raise ValueError("No whole-component split can retain both weak classes in train and validation.")
    current_score, initial, current = best_initial
    selected = set(initial)
    initial_score, iterations = current_score, 0
    while True:
        best = None
        for index, vector in enumerate(vectors):
            sign = -1 if index in selected else 1
            changed = tuple(a + sign * b for a, b in zip(current, vector))
            if not feasible(changed):
                continue
            candidate_score = score(changed)
            if candidate_score < current_score and (best is None or candidate_score < best[0]):
                best = (candidate_score, index, changed)
        if best is None:
            break
        current_score, index, current = best
        selected.symmetric_difference_update({index})
        iterations += 1
    denominator = scale * q * q
    optimization = {
        **OPTIMIZATION_SPEC, "seed": seed, "validation_fraction": str(fraction),
        "class_component_counts": class_groups, "component_order": [group["component_id"] for group in ordered],
        "initial_validation_components": [ordered[index]["component_id"] for index in initial],
        "strict_improvement_steps": iterations, "objective_exact": str(Fraction(current_score, denominator)),
        "initial_objective_exact": str(Fraction(initial_score, denominator)),
        "realized_validation_clip_fraction": current[0] / total[0],
        "global_optimum_claimed": False,
    }
    validation_ids = {key for index in selected for key in ordered[index]["sample_ids"]}
    return validation_ids, optimization


def plan_grouped_split(records, *, seed=42, validation_fraction=0.2,
                       expected_official_train_count=None, expected_official_test_count=None):
    """Group, quarantine, and split official training inputs without test targets.

    Training components touching any official test member are quarantined from
    training/validation. All official test inputs remain in the test set.
    Training-only exact-byte/content duplicate sets with contradictory binary
    weak labels quarantine their entire component. Different normal/anomalous
    *segments* in an origin are allowed and are never mistaken for a conflict.
    Raw files and official membership are never changed. Both weak classes must
    be feasible in each holdout; otherwise this function fails explicitly.
    """
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    if (isinstance(validation_fraction, bool) or not isinstance(validation_fraction, (int, float, Fraction))
            or not isfinite(float(validation_fraction)) or not 0 < validation_fraction < 1):
        raise ValueError("validation_fraction must be a finite fraction strictly between zero and one.")
    fraction = validation_fraction if isinstance(validation_fraction, Fraction) else Fraction(str(validation_fraction))
    rows = validate_records(records, expected_official_train_count=expected_official_train_count,
                            expected_official_test_count=expected_official_test_count)
    by_id = {row["sample_id"]: row for row in rows}
    components, links = _components(rows)
    conflict_sets = []
    for field in ("sha256", "decoded_sha256"):
        buckets = defaultdict(list)
        for row in rows:
            if row["official_split"] == "train" and field in row:
                buckets[row[field]].append(row)
        for digest, members in sorted(buckets.items()):
            if len({member["training_weak_codes"] == ["A"] for member in members}) > 1:
                conflict_sets.append({"field": field, "value": digest,
                                      "sample_ids": sorted(member["sample_id"] for member in members)})
    conflict_ids = {key for conflict in conflict_sets for key in conflict["sample_ids"]}
    eligible, quarantined = [], []
    for component in components:
        reasons = []
        if component["official_train_ids"] and component["official_test_ids"]:
            reasons.append("training_component_connected_to_official_test")
        if conflict_ids.intersection(component["sample_ids"]):
            reasons.append("exact_duplicate_conflicting_training_binary_weak_labels")
        component["quarantine_reasons"] = reasons
        if reasons:
            quarantined.extend(component["official_train_ids"])
        elif component["official_train_ids"]:
            eligible.append(component)
    validation_ids, optimization = _partition(eligible, by_id, seed, fraction)
    eligible_ids = {key for component in eligible for key in component["sample_ids"]}
    splits = {
        "train": sorted(eligible_ids - validation_ids), "val": sorted(validation_ids),
        "test": [row["sample_id"] for row in rows if row["official_split"] == "test"],
        "quarantined_training": sorted(quarantined),
    }
    for component in components:
        if component["quarantine_reasons"]:
            component["training_assignment"] = "quarantined_training" if component["official_train_ids"] else None
        elif component["official_train_ids"]:
            component["training_assignment"] = "val" if component["sample_ids"][0] in validation_ids else "train"
        else:
            component["training_assignment"] = None
    return {
        "purpose": "metadata_only_XD_source_origin_grouped_holdout", "schema_version": 1,
        "records": rows, "components": components, "grouping_links": links, "splits": splits,
        "counts": {split: len(ids) for split, ids in splits.items()},
        "training_weak_label_counts": {split: _counts([by_id[key] for key in splits[split]])
                                       for split in ("train", "val", "quarantined_training")},
        "conflicting_training_duplicate_sets": conflict_sets, "optimization": optimization,
        "test_weak_labels_parsed": False, "frame_targets_read": False, "model_outputs_used": False,
        "official_test_membership_preserved": True, "raw_files_modified": False,
        "independence_proven": False,
        "limitations": ["Exact case-sensitive origins cannot resolve title aliases or unseen partial footage reuse.",
                        "Hashes join exact complete inputs only; absence of a match is not proof of independence.",
                        "Caller must verify current bytes and pin any decoded-content hash definition.",
                        "Whole-component constraints may prevent an exact validation percentage or per-category balance.",
                        "Filename classes are video-level weak labels, never frame-level targets."],
    }
