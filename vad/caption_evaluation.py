"""Read-only test caption evaluation within supplied reference intervals.

This is oracle-interval captioning: reference timestamps define the visual clip,
and reference words are used only for teacher-forced loss. Neither these words
nor these intervals may enter the anomaly prediction/evaluation pipeline.
"""
from __future__ import annotations

from collections import Counter
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .data import _video_options, decode_segment
from .utils import autocast_context


class TestCaptionReferenceDataset(Dataset):
    """Decode only eligible held-out captions; never alter vocabulary or splits."""

    def __init__(self, refs, tokenizer, video_config):
        self.frames, self.size, _, _ = _video_options(video_config)
        self.max_length = int(video_config.get("max_caption_length", 64))
        if self.max_length < 2:
            raise ValueError("Caption length must leave room for BOS and EOS.")
        self.tokenizer = tokenizer
        self.records = []
        seen = set()
        for row in refs:
            if (row.get("split") != "test"
                    or row.get("eligible_for_active_caption_manifest") is not True
                    or row.get("validation_flags") or row.get("exclusion_reasons")
                    or row.get("annotation_use") != "evaluation_reference_only"):
                raise ValueError("Caption evaluation accepts only eligible test references.")
            annotation_id = row["annotation_id"]
            if annotation_id in seen:
                raise ValueError("Duplicate test caption annotation ID.")
            seen.add(annotation_id)
            start, end = float(row["start_seconds"]), float(row["end_seconds"])
            if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
                raise ValueError("Invalid held-out caption reference interval.")
            if not isinstance(row["caption"], str):
                raise ValueError("Caption reference must be a string.")
            # Keep only required fields; no class labels or path text enter a model.
            self.records.append({
                "annotation_id": annotation_id, "sample_id": row["sample_id"],
                "video_path": row["video_path"], "caption": row["caption"],
                "start_seconds": start, "end_seconds": end,
            })
        if not self.records:
            raise ValueError("Test caption evaluation requires nonempty references.")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        decoded = decode_segment(row["video_path"], row["start_seconds"],
                                 row["end_seconds"], self.frames, self.size)
        return {
            "video": decoded["video"],
            "tokens": torch.tensor(self.tokenizer.encode(row["caption"], self.max_length), dtype=torch.long),
            "index": index,
        }


def _loss_statistics(logits, targets, pad_id):
    """Return exact summed NLL and non-padding count, including reference EOS."""
    if logits.ndim != 3 or targets.shape != logits.shape[:2]:
        raise ValueError("Caption logits and target sequence dimensions disagree.")
    count = int(targets.ne(pad_id).sum().item())
    if count < 1:
        raise ValueError("Caption has no non-padding target tokens.")
    total = F.cross_entropy(logits.float().transpose(1, 2), targets,
                            ignore_index=pad_id, reduction="sum")
    value = float(total.item())
    if not math.isfinite(value):
        raise ValueError("Non-finite caption cross entropy.")
    return value, count


@torch.no_grad()
def evaluate_caption_references(model, tokenizer, refs, video_config,
                                device, dtype, output_path) -> dict[str, Any]:
    """Write greedy captions and CE on fixed test reference intervals, batch size 1.

    ``refs`` is an already integrity-checked test reference manifest. Predictions
    must be computed with a checkpoint chosen on validation before calling this
    function. No checkpoint selection, fitting, optimizer, or vocabulary mutation
    occurs here. Decode failures propagate, and partial output is removed.
    """
    device = torch.device(device)
    dataset = TestCaptionReferenceDataset(refs, tokenizer, video_config)
    if dataset.max_length > int(model.max_caption_tokens):
        raise ValueError("Reference token limit exceeds model positional capacity.")
    limit = min(dataset.max_length - 1, int(model.max_caption_tokens) - 1)
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite caption evaluation: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Decoding workers return CPU tensors only; all device transfer is here.
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4,
                        prefetch_factor=2, pin_memory=device.type == "cuda",
                        persistent_workers=False)
    model.eval()
    total_nll, total_tokens, sum_caption_ce = 0.0, 0, 0.0
    reference_tokens, reference_unknown, retained_unknown = 0, 0, 0
    truncated_references, generated_without_eos = 0, 0
    generated_tokens, repeated_tokens = 0, 0
    trigram_total, repeated_trigrams, empty_generations = 0, 0, 0
    generated_texts = Counter()
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=output_path.name + ".", suffix=".tmp", dir=output_path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            for batch_index, batch in enumerate(loader):
                row = dataset.records[int(batch["index"].item())]
                tokens = batch["tokens"].to(device, non_blocking=True)
                video = batch["video"].to(device, non_blocking=True)
                with autocast_context(device, dtype):
                    encoded = model.encode(video)
                    inputs = tokens[:, :-1]
                    logits = model.caption_logits(encoded, inputs,
                                                   attention_mask=inputs.ne(tokenizer.pad_id))
                    nll, count = _loss_statistics(logits, tokens[:, 1:], tokenizer.pad_id)
                    generated = model.generate(encoded, max_tokens=limit)["token_ids"][0].cpu().tolist()
                ce = nll / count
                total_nll += nll
                total_tokens += count
                sum_caption_ce += ce
                lexical = tokenizer.tokenize(row["caption"])
                reference_tokens += len(lexical)
                reference_unknown += sum(word not in tokenizer.token_to_id for word in lexical)
                retained_unknown += int(tokens.eq(tokenizer.unk_id).sum().item())
                truncated = len(lexical) > dataset.max_length - 2
                truncated_references += int(truncated)
                has_eos = tokenizer.eos_id in generated
                generated_without_eos += int(not has_eos)
                content = []
                for value in generated:
                    if value == tokenizer.eos_id:
                        break
                    if value not in (tokenizer.pad_id, tokenizer.bos_id):
                        content.append(value)
                generated_tokens += len(content)
                repeated_tokens += len(content) - len(set(content))
                trigrams = [tuple(content[i:i + 3]) for i in range(max(0, len(content) - 2))]
                trigram_total += len(trigrams)
                repeated_trigrams += len(trigrams) - len(set(trigrams))
                empty_generations += int(not content)
                generated_text = tokenizer.decode(generated)
                generated_texts[generated_text] += 1
                record = {
                    "annotation_id": row["annotation_id"], "sample_id": row["sample_id"],
                    "reference_start_seconds": row["start_seconds"],
                    "reference_end_seconds": row["end_seconds"],
                    "reference_text": row["caption"], "generated_greedy_caption": generated_text,
                    "teacher_forced_ce": ce, "teacher_forced_nll_sum": nll,
                    "teacher_forced_target_tokens": count, "reference_truncated": truncated,
                    "generated_token_ids": generated, "generated_has_eos": has_eos,
                    "protocol": "reference_interval_oracle_captioning",
                }
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                if (batch_index + 1) % 100 == 0 or batch_index + 1 == len(dataset):
                    print(f"Caption test references {batch_index + 1}/{len(dataset)}", flush=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, output_path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
    captions = len(dataset)
    return {
        "protocol": "reference_interval_oracle_captioning", "split": "test",
        "caption_count": captions,
        "video_count": len({row["sample_id"] for row in dataset.records}),
        "caption_teacher_forced_ce": sum_caption_ce / captions,
        "caption_token_weighted_teacher_forced_ce": total_nll / total_tokens,
        "teacher_forced_target_tokens": total_tokens,
        "reference_lexical_tokens_before_truncation": reference_tokens,
        "reference_unknown_tokens_before_truncation": reference_unknown,
        "reference_unknown_token_fraction_before_truncation": reference_unknown / reference_tokens if reference_tokens else 0.0,
        "reference_unknown_tokens_retained": retained_unknown,
        "truncated_reference_count": truncated_references,
        "reference_max_length_including_bos_eos": dataset.max_length,
        "greedy_max_generated_tokens_including_eos": limit,
        "generation_without_eos_count": generated_without_eos,
        "empty_generation_count": empty_generations,
        "distinct_generated_caption_count": len(generated_texts),
        "repeated_generated_caption_count": captions - len(generated_texts),
        "generated_lexical_token_count": generated_tokens,
        "repeated_token_within_caption_fraction": repeated_tokens / generated_tokens if generated_tokens else 0.0,
        "repeated_trigram_within_caption_fraction": repeated_trigrams / trigram_total if trigram_total else 0.0,
        "output_jsonl": str(output_path.resolve()),
        "averaging": "Macro caption CE gives each caption equal weight; token-weighted CE weights non-PAD targets including EOS.",
        "limitation": "Reference timestamps supply oracle event intervals; this is not dense captioning, temporal localization, or anomaly detection. Repetition statistics are descriptive, not BLEU/METEOR/CIDEr or semantic accuracy.",
    }
