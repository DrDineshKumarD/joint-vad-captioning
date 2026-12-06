#!/usr/bin/env python3
"""Pinned, label-free, resumable native-context TEVAD TEST caption extraction.

Full execution requires a separate test readiness receipt. This worker does
not read anomaly labels, reference captions, or test scores.
"""
from pathlib import Path
from collections import deque
from datetime import datetime, timezone
from types import SimpleNamespace
import argparse
import builtins
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import math
import os
import shutil
import signal
import sys
import time
import traceback
import uuid

ROOT = Path(__import__('os').environ['TEVAD_RESEARCH_ROOT'])
STOP = False
os.environ.update(PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1',
    TRANSFORMERS_OFFLINE='1', CUBLAS_WORKSPACE_CONFIG=':4096:8', CUDA_VISIBLE_DEVICES='0')
sys.dont_write_bytecode = True


def now(): return datetime.now(timezone.utc).isoformat()


def require(value, message):
    if not value: raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def syncdir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)


def write_json(path, data):
    path = Path(path); temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temp.open('w') as stream:
        json.dump(data, stream, indent=2); stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, path); syncdir(path.parent)


def request_stop(signum, frame):
    global STOP
    STOP = True


class GracefulStop(Exception): pass


def alignment(row, support, snippet):
    import numpy as np
    n = row['native_frame_count']; start = 16 * snippet
    ordinals = np.minimum(np.arange(start, start + 64, dtype=np.int64), n - 1)
    require(np.array_equal(ordinals[:16], support['input_ordinals0'][snippet]), 'Native first16 ordinal mismatch')
    require(int(support['native_support_start0'][snippet]) == start and
        int(support['native_support_stop0'][snippet]) == min(start + 16, n), 'Native support interval mismatch')
    return {'snippet_index0': snippet, 'native_support_start0': start,
        'native_support_stop0': min(start + 16, n), 'ordinals0': ordinals,
        'padding_mask': np.arange(start, start + 64) >= n,
        'frame_pts': support['frame_pts'][ordinals],
        'time_base_num': support['frame_time_base_num'][ordinals],
        'time_base_den': support['frame_time_base_den'][ordinals]}


ARRAY_KEYS = ('snippet_index0', 'native_support_start0', 'native_support_stop0',
    'ordinals0', 'padding_mask', 'frame_pts', 'time_base_num', 'time_base_den')


def commit_chunk(video_dir, contract, row, start_position, records, alignments):
    import numpy as np
    require(records and len(records) == len(alignments) <= contract['chunk_contexts'], 'Invalid chunk size')
    stop = start_position + len(records)
    name = f'chunk_{start_position:09d}_{stop:09d}'
    final = video_dir / name
    require(not final.exists(), 'Refuse to overwrite existing chunk')
    stage = video_dir / ('.staging_' + uuid.uuid4().hex); stage.mkdir()
    with (stage / 'captions.jsonl').open('w') as stream:
        for record in records: stream.write(json.dumps(record, sort_keys=True) + '\n')
        stream.flush(); os.fsync(stream.fileno())
    arrays = {key: np.stack([value[key] for value in alignments]) for key in ARRAY_KEYS}
    with (stage / 'alignment.npz').open('wb') as stream:
        np.savez(stream, **arrays); stream.flush(); os.fsync(stream.fileno())
    manifest = {'schema': 'tevad_native_caption_chunk_v1', 'contract_sha256': contract['contract_sha256'],
        'video_input_sha256': canonical(row), 'video_id': row['video_id'], 'split': row['split'],
        'scope_position_start0': start_position, 'scope_position_stop0': stop,
        'snippet_indices0': [record['snippet_index0'] for record in records], 'records': len(records),
        'files': {name: {'sha256': sha(stage / name), 'bytes': (stage / name).stat().st_size}
            for name in ('captions.jsonl', 'alignment.npz')}, 'completed_utc': now()}
    write_json(stage / 'chunk_manifest.json', manifest); syncdir(stage)
    os.rename(stage, final); syncdir(video_dir)
    return manifest


def load_chunks(video_dir, contract, row, support, selected):
    """Accept only a checksum-valid prefix of the declared context order."""
    import numpy as np
    cursor = 0; manifests = []
    for directory in sorted(video_dir.glob('chunk_*')):
        require(directory.is_dir() and not directory.is_symlink(), 'Invalid chunk directory')
        manifest = json.loads((directory / 'chunk_manifest.json').read_text())
        require(manifest['schema'] == 'tevad_native_caption_chunk_v1' and
            manifest['contract_sha256'] == contract['contract_sha256'] and
            manifest['video_input_sha256'] == canonical(row), 'Changed chunk contract or source inputs')
        a = manifest['scope_position_start0']; b = manifest['scope_position_stop0']
        require(a == cursor and a < b <= len(selected) and b - a <= contract['chunk_contexts'], 'Chunk gap, duplicate, or range mismatch')
        require(directory.name == f'chunk_{a:09d}_{b:09d}' and
            manifest['snippet_indices0'] == selected[a:b] and manifest['records'] == b - a,
            'Chunk scope identity mismatch')
        require(set(manifest['files']) == {'captions.jsonl', 'alignment.npz'}, 'Unexpected chunk files')
        for name, pin in manifest['files'].items():
            path = directory / name
            require(not path.is_symlink() and path.stat().st_size == pin['bytes'] and sha(path) == pin['sha256'], 'Corrupt chunk payload')
        records = [json.loads(line) for line in (directory / 'captions.jsonl').read_text().splitlines()]
        require(len(records) == b - a, 'Caption chunk count differs')
        with np.load(directory / 'alignment.npz', allow_pickle=False) as bank:
            require(set(bank.files) == set(ARRAY_KEYS), 'Unexpected alignment arrays')
            for offset, snippet in enumerate(selected[a:b]):
                record = records[offset]; expected = alignment(row, support, snippet)
                require(record['video_id'] == row['video_id'] and record['snippet_index0'] == snippet and
                    len(record['token_ids']) == 20 and all(type(x) is int for x in record['token_ids']) and
                    isinstance(record['caption'], str) and math.isfinite(record['log_confidence']) and
                    len(record['preprocessed_tensor_sha256']) == 64, 'Invalid saved caption row')
                for key in ARRAY_KEYS:
                    require(len(bank[key]) == b - a and np.array_equal(bank[key][offset], expected[key]), 'Saved alignment differs from admitted native support')
        manifests.append({'path': str(directory / 'chunk_manifest.json'), 'sha256': sha(directory / 'chunk_manifest.json')})
        cursor = b
    return cursor, manifests


def install_guards(rows, output, protocol, protocol_path):
    allowed = {str(Path(row['video_path']).resolve()) for row in rows}
    dataset = Path(__import__('os').environ['TEVAD_DATA_ROOT']).resolve()
    denied = {str(ROOT / 'reports/published_baseline_preparation_20261024/protocol_review/parent_mapping.json'),
        str(ROOT / 'reports/rtfm_verification_recovery_20261027/development_feature_manifest.json'),
        str(ROOT / 'reports/rtfm_training_preparation_sanitized_20261027/development_identity_registry.json')}
    for row in rows: denied.add(str(Path(row['provenance_record']['path']).resolve()))
    allowed_project = {str(Path(path).resolve()) for path in protocol['caption_pins_sha256']}
    allowed_project.update(str(Path(row['support']['path']).resolve()) for row in rows)
    allowed_project.update((str(Path(protocol['label_free_manifest']['path']).resolve()), str(protocol_path)))
    if 'six_context_reference' in protocol:
        allowed_project.add(str(Path(protocol['six_context_reference']['path']).resolve()))
    protected = [ROOT / name for name in ('reports', 'cache', 'runs', 'data', 'configs', 'manifests')]
    protected.extend((ROOT / 'baselines/upstream/TEVAD/list', ROOT / 'baselines/upstream/TEVAD_SwinBERT/datasets'))
    audit = {'dataset': set(), 'project': set()}
    def guarded(original):
        def call(file, *args, **kwargs):
            if isinstance(file, (str, bytes, os.PathLike)):
                path = Path(os.fsdecode(file)).resolve()
                if str(path) in denied: raise PermissionError('Label-bearing provenance path is outside extractor runtime')
                if path.is_relative_to(dataset):
                    if str(path) not in allowed: raise PermissionError('Only sealed test media allowed')
                    audit['dataset'].add(str(path))
                if any(path.is_relative_to(root) for root in protected):
                    if not path.is_relative_to(output) and str(path) not in allowed_project:
                        raise PermissionError('Unlisted project data, labels, cache, or scoring path outside extraction scope')
                    audit['project'].add(str(path))
            return original(file, *args, **kwargs)
        return call
    builtins.open = guarded(builtins.open); io.open = guarded(io.open)
    return audit


def setup_model(protocol):
    import torch
    torch.set_num_threads(4); torch.manual_seed(88); torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'One CUDA GPU required; no CPU fallback')
    for package, version in protocol['runtime_versions'].items():
        require(importlib.metadata.version(package) == version, f'Runtime version changed: {package}')
    helper_path = Path(protocol['constructor_helper']['path'])
    require(sha(helper_path) == protocol['constructor_helper']['sha256'], 'Constructor helper hash changed')
    spec = importlib.util.spec_from_file_location('tevad_frozen_strict_construct', helper_path)
    helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
    sys.path.insert(0, str(helper.SOURCE))
    from src.layers.bert.tokenization_bert import BertTokenizer
    from src.datasets.caption_tensorizer import build_tensorizer
    from src.datasets.data_utils.video_transforms import Compose, Resize, CenterCrop, Normalize
    from src.datasets.data_utils.volume_transforms import ClipToTensor
    args = SimpleNamespace(**json.loads(helper.ARGS.read_text())); args.device = torch.device('cuda:0')
    require(args.max_num_frames == 64 and args.max_img_seq_length == 1568 and args.max_gen_length == 20 and
        args.num_beams == 1 and args.img_res == 224, 'Saved caption shape or generation configuration changed')
    tokenizer = BertTokenizer(str(helper.TOKENIZER / 'vocab.txt'), do_lower_case=args.do_lower_case)
    special = json.loads((helper.TOKENIZER / 'special_tokens_map.json').read_text())
    require(all(getattr(tokenizer, key) == value for key, value in special.items()), 'Special tokenizer map differs')
    require(json.loads((helper.TOKENIZER / 'added_tokens.json').read_text()) == {}, 'Unexpected added tokens')
    tensorizer = build_tensorizer(args, tokenizer, is_train=False)
    transform = Compose([Resize(args.img_res), CenterCrop((args.img_res, args.img_res)),
        ClipToTensor(channel_nb=3), Normalize(mean=[.485, .456, .406], std=[.229, .224, .225])])
    ids = tokenizer.convert_tokens_to_ids([tokenizer.cls_token, tokenizer.sep_token, tokenizer.pad_token, tokenizer.mask_token])
    require(ids == [101, 102, 0, 103], 'Special token IDs differ')
    model, _ = helper.construct(torch, args); model = model.to(args.device).float().eval()
    return torch, model, args, tokenizer, tensorizer, transform, ids


def run(args):
    started = time.perf_counter(); protocol_path = Path(args.protocol).resolve()
    require(sha(protocol_path) == args.protocol_sha256, 'Protocol hash mismatch')
    protocol = json.loads(protocol_path.read_text())
    require(protocol['schema'] == 'tevad_native_test_caption_execution_v1', 'Unknown execution protocol')
    require(sha(__file__) == protocol['runner_sha256'], 'Worker code differs from execution seal')
    mode = protocol['mode']; require(mode in ('bounded-smoke', 'full'), 'Invalid mode')
    require(args.stop_after_new_contexts >= 0 and (mode == 'bounded-smoke' or args.stop_after_new_contexts == 0),
        'Operational stop-after control is limited to the bounded smoke drill')
    require(protocol['batch_size'] == 2 and protocol['chunk_contexts'] == 128, 'Only reviewed batch2/chunk128 supported')
    manifest_ref = protocol['label_free_manifest']; manifest_path = Path(manifest_ref['path'])
    require(sha(manifest_path) == manifest_ref['sha256'], 'Label-free manifest changed')
    manifest = json.loads(manifest_path.read_text()); rows = manifest['rows']
    require(manifest['schema'] == 'tevad_label_free_test_caption_inputs_v1' and
        manifest['contains_labels'] is False and manifest['contains_test_rows'] is True, 'Wrong input scope')
    require(all(set(row) == set(protocol['allowed_row_fields']) and row['split'] == 'test' for row in rows), 'Forbidden manifest fields or split')
    require(len({row['video_id'] for row in rows}) == len(rows), 'Duplicate videos')
    if mode == 'full':
        require(len(rows) == 290 and sum(row['native_snippet_count'] for row in rows) == 69634, 'Incomplete full test scope')
        require(args.readiness and args.readiness_sha256, 'Full run requires independently pinned readiness receipt')
        readiness = json.loads(Path(args.readiness).read_text())
        require(sha(args.readiness) == args.readiness_sha256 and
            readiness['status'] == 'PASS_TEST_CAPTION_EXTRACTION_ONLY' and readiness['full_caption_extraction_admitted'] is True,
            'Full readiness has not passed')
        for path in (str(protocol_path), str(Path(__file__).resolve()), str(manifest_path)):
            require(readiness['inputs_sha256'].get(path) == sha(path), 'Readiness does not bind actual execution files')
    else:
        require(len(rows) == 2 and all(row['split'] == 'test' for row in rows) and protocol['total_contexts'] == 6,
            'Bounded smoke requires two test videos and six contexts')
    output = Path(protocol['output_root']).resolve()
    require(output.is_relative_to(ROOT / 'reports/tevad_test_caption_extraction_20261205'), 'Unexpected output root')
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / '.writer.lock').open('a+')
    try: fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError: raise RuntimeError('Another caption worker holds the output lock')
    contract = {'contract_sha256': args.protocol_sha256, 'chunk_contexts': protocol['chunk_contexts']}
    job = {'schema': 'tevad_native_caption_job_v1', 'pid': os.getpid(), 'mode': mode, 'status': 'running',
        'started_utc': now(), 'protocol_sha256': args.protocol_sha256, 'training_running': False,
        'test_scoring_running': False, 'contexts_completed': 0, 'new_caption_contexts': 0,
        'full_development_caption_generation_running': mode == 'full', 'GPU_caption_generation_running': False,
        'total_contexts': protocol['total_contexts'], 'videos_completed': 0, 'total_videos': len(rows)}
    report = {'status': 'STARTED', 'mode': mode, 'scientific_baseline_admitted': False,
        'training_performed': False, 'test_references_accessed': False, 'videos': []}
    def heartbeat(stage, **values):
        job.update(values); job.update(stage=stage, updated_utc=now()); write_json(output / 'job.json', job)
        print(json.dumps({'utc': now(), 'stage': stage, **values}), flush=True)
    current_row = None
    try:
        heartbeat('verify_source_and_asset_pins')
        for path, digest in protocol['caption_pins_sha256'].items(): require(sha(path) == digest, f'Changed source or asset: {path}')
        audit = install_guards(rows, output, protocol, protocol_path)
        import av
        import numpy as np
        from PIL import Image
        heartbeat('strict_model_construction')
        torch, model, saved, tokenizer, tensorizer, transform, ids = setup_model(protocol)
        reference = None
        # Test videos have no reference captions or predetermined model outputs.
        # Runtime alignment, finite output and frozen asset checks remain mandatory.
        for row in rows:
            current_row = row; n = row['native_frame_count']; total = row['native_snippet_count']
            require(total == (n + 15) // 16 and n > 0, 'Native frame/context count mismatch')
            selected = list(range(total)) if mode == 'full' else [0, 1, total - 1]
            require(len(set(selected)) == len(selected), 'Duplicate smoke context')
            video_dir = output / 'videos' / row['video_id']; video_dir.mkdir(parents=True, exist_ok=True)
            require(not (video_dir / 'quarantine.json').exists(), 'Video quarantined; independent resolution required')
            heartbeat('verify_native_source', video_id=row['video_id'])
            require(sha(row['video_path']) == row['raw_sha256'] and sha(row['support']['path']) == row['support']['sha256'], 'Raw video or support hash changed')
            with np.load(row['support']['path'], allow_pickle=False) as source:
                support = {key: source[key].copy() for key in source.files}
            for key in ('frame_pts', 'frame_time_base_num', 'frame_time_base_den', 'frame_rgb_sha256'):
                require(len(support[key]) == n, 'Incomplete native source support')
            require(len(support['input_ordinals0']) == total, 'Snippet support count differs')
            cursor, chunks = load_chunks(video_dir, contract, row, support, selected)
            job['contexts_completed'] += cursor; cached = cursor; processed = 0
            pending = []; buffer_records = []; buffer_alignments = []; chunk_start = cursor
            def flush():
                nonlocal chunk_start
                if buffer_records:
                    require(shutil.disk_usage(output).free >= protocol['minimum_free_bytes'], 'Insufficient free storage')
                    committed = commit_chunk(video_dir, contract, row, chunk_start, buffer_records, buffer_alignments)
                    path = video_dir / f'chunk_{chunk_start:09d}_{chunk_start + len(buffer_records):09d}' / 'chunk_manifest.json'
                    chunks.append({'path': str(path), 'sha256': sha(path)})
                    chunk_start += len(buffer_records); buffer_records.clear(); buffer_alignments.clear()
                    heartbeat('chunk_committed', committed_scope_positions=chunk_start)
            def infer():
                if not pending: return
                require(shutil.disk_usage(output).free >= protocol['minimum_free_bytes'], 'Insufficient free storage')
                free, _ = torch.cuda.mem_get_info()
                require(free + torch.cuda.memory_allocated() - protocol['memory_margin_bytes'] >= protocol['batch2_predicted_peak_bytes'], 'GPU memory safety guard')
                samples = [tensorizer.tensorize_example_e2e('', item[1]) for item in pending]; data = []
                try:
                    for k in range(5): data.append(torch.stack([sample[k] for sample in samples]).to(saved.device))
                    kwargs = {'is_decode': True, 'input_ids': data[0], 'attention_mask': data[1],
                        'token_type_ids': data[2], 'img_feats': data[3], 'masked_pos': data[4],
                        'do_sample': False, 'bos_token_id': ids[0], 'pad_token_id': ids[2],
                        'eos_token_ids': [ids[1]], 'mask_token_id': ids[3],
                        'add_od_labels': saved.add_od_labels, 'od_labels_start_posid': saved.max_seq_a_length,
                        'max_length': saved.max_gen_length, 'num_beams': saved.num_beams,
                        'temperature': saved.temperature, 'top_k': saved.top_k, 'top_p': saved.top_p,
                        'repetition_penalty': saved.repetition_penalty, 'length_penalty': saved.length_penalty,
                        'num_return_sequences': saved.num_return_sequences, 'num_keep_best': saved.num_keep_best}
                    heartbeat('GPU_caption_batch', batch_contexts=len(pending), GPU_caption_generation_running=True)
                    torch.cuda.synchronize(); tick = time.perf_counter()
                    with torch.no_grad(): result = model(**kwargs)
                    torch.cuda.synchronize(); elapsed = time.perf_counter() - tick
                    cpu = [value.detach().cpu() for value in result]
                    require(all(bool(torch.isfinite(value).all()) for value in cpu) and
                        cpu[0].shape == (len(pending), 1, 20), 'Invalid caption output')
                    for position, (align, image, tensor_hash) in enumerate(pending):
                        token = cpu[0][position, 0].tolist(); confidence = float(cpu[1][position, 0])
                        record = {'video_id': row['video_id'], 'snippet_index0': align['snippet_index0'],
                            'token_ids': token, 'log_confidence': confidence,
                            'caption': tokenizer.decode(token, skip_special_tokens=True),
                            'preprocessed_tensor_sha256': tensor_hash}
                        if reference is not None:
                            expected = reference[(row['video_id'], align['snippet_index0'])]
                            require(tensor_hash == expected['preprocessed_tensor_sha256'] and
                                token == expected['outputs'][0]['token_ids'] and
                                abs(confidence - expected['outputs'][0]['log_confidence'][0][0]) <= 1e-4,
                                'Smoke output differs from admitted reference')
                        buffer_records.append(record); buffer_alignments.append(align)
                        job['new_caption_contexts'] += 1; job['contexts_completed'] += 1
                        if len(buffer_records) == contract['chunk_contexts']: flush()
                    job['forward_seconds'] = job.get('forward_seconds', 0.) + elapsed
                    job['GPU_forward_calls'] = job.get('GPU_forward_calls', 0) + 1
                    del result, cpu, kwargs
                except torch.OutOfMemoryError as exc:
                    raise RuntimeError('GPU OOM; no automatic batch/precision/context change') from exc
                finally:
                    data.clear(); pending.clear()
                heartbeat('GPU_batch_complete', GPU_caption_generation_running=False)
            frames = deque(maxlen=64); whole = hashlib.sha256(); count = 0
            with av.open(row['video_path']) as container:
                stream = next(stream for stream in container.streams.video if stream.index == row['footage_stream_index'])
                stream.thread_type = 'NONE'; stream.thread_count = 1
                for index, frame in enumerate(container.decode(stream)):
                    require(index < n and not frame.is_corrupt and frame.pts == int(support['frame_pts'][index]) and
                        frame.time_base.numerator == int(support['frame_time_base_num'][index]) and
                        frame.time_base.denominator == int(support['frame_time_base_den'][index]), 'Native PTS/timebase/frame identity mismatch')
                    rgb = frame.to_ndarray(format='rgb24'); content = rgb.tobytes(); whole.update(content)
                    require(hashlib.sha256(content).hexdigest().encode() == support['frame_rgb_sha256'][index], 'Native RGB frame hash mismatch')
                    frames.append((index, rgb)); count = index + 1
                    while processed < len(selected) and min(16 * selected[processed] + 63, n - 1) <= index:
                        snippet = selected[processed]; aligned = alignment(row, support, snippet)
                        if processed >= cached:
                            available = dict(frames)
                            require(all(int(k) in available for k in aligned['ordinals0']), 'Streaming context not in bounded frame buffer')
                            image = transform([Image.fromarray(available[int(k)]) for k in aligned['ordinals0']]).permute(1, 0, 2, 3).contiguous()
                            require(image.shape == (64, 3, 224, 224) and image.dtype == torch.float32 and bool(torch.isfinite(image).all()), 'Invalid preprocessed native context')
                            pending.append((aligned, image, hashlib.sha256(image.numpy().tobytes()).hexdigest()))
                            if len(pending) == 2: infer()
                            if args.stop_after_new_contexts and job['new_caption_contexts'] >= args.stop_after_new_contexts:
                                request_stop(0, None)
                        processed += 1
                        if STOP:
                            infer(); flush(); raise GracefulStop('Signal checkpoint saved at context boundary')
                    if index % 1024 == 0: heartbeat('native_decode', decoded_frames=count, scope_positions_seen=processed)
                    if STOP:
                        infer(); flush(); raise GracefulStop('Signal checkpoint saved at frame boundary')
            require(count == n and whole.hexdigest() == row['full_rgb_stream_sha256'], 'EOF or full native RGB stream mismatch')
            require(processed == len(selected), 'Incomplete selected native contexts')
            infer(); flush()
            require(sha(row['video_path']) == row['raw_sha256'] and sha(row['support']['path']) == row['support']['sha256'], 'Raw/source changed during extraction')
            final_count, final_chunks = load_chunks(video_dir, contract, row, support, selected)
            require(final_count == len(selected), 'Incomplete chunk coverage')
            completion = {'schema': 'tevad_native_caption_video_completion_v1', 'video_id': row['video_id'],
                'split': row['split'], 'mode': mode, 'full_development_video_caption_coverage': mode == 'full',
                'contract_sha256': args.protocol_sha256, 'video_input_sha256': canonical(row),
                'contexts': len(selected), 'native_frames_verified': count, 'EOF_reached': True,
                'full_rgb_stream_sha256': whole.hexdigest(), 'raw_sha256': row['raw_sha256'],
                'support_sha256': row['support']['sha256'], 'visual_feature_provenance': row['visual_feature'],
                'chunks': final_chunks, 'completed_utc': now()}
            write_json(video_dir / 'completion.json', completion)
            report['videos'].append(completion); job['videos_completed'] += 1
            heartbeat('video_scope_completed', cached_contexts_reused=cached)
            if STOP: raise GracefulStop('Signal checkpoint saved after video completion')
        for path, digest in protocol['caption_pins_sha256'].items(): require(sha(path) == digest, 'Post-run asset or source changed')
        require(job['contexts_completed'] == protocol['total_contexts'], 'Global context coverage mismatch')
        report['status'] = 'CAPTION_SCOPE_COMPLETED_PENDING_INDEPENDENT_ADMISSION'
        report['guarded_dataset_paths_opened'] = sorted(audit['dataset'])
        report['guarded_project_paths_opened'] = sorted(audit['project'])
        report['all_source_and_asset_pins_unchanged'] = True
        job['status'] = 'completed_caption_scope_only'
        return 0
    except GracefulStop as exc:
        report['status'] = 'CHECKPOINTED_INTERRUPTION_RESUMABLE'; report['reason'] = str(exc)
        job['status'] = 'checkpointed_interruption_resumable'
        return 75
    except Exception as exc:
        error = {'type': type(exc).__name__, 'message': str(exc), 'traceback': traceback.format_exc()}
        report['status'] = 'FAILED_CLOSED_CAPTION_EXTRACTION'; report['error'] = error
        job['status'] = 'failed_closed'
        if current_row is not None:
            directory = output / 'videos' / current_row['video_id']; directory.mkdir(parents=True, exist_ok=True)
            write_json(directory / 'quarantine.json', {'video_id': current_row['video_id'],
                'protocol_sha256': args.protocol_sha256, 'error': error, 'quarantined_utc': now()})
        print(traceback.format_exc(), flush=True); return 1
    finally:
        report.update(completed_utc=now(), elapsed_seconds=time.perf_counter() - started,
            protocol_sha256=args.protocol_sha256, runner_sha256=sha(__file__),
            contexts_completed=job['contexts_completed'], new_caption_contexts=job['new_caption_contexts'])
        attempts = output / 'attempts'; attempts.mkdir(exist_ok=True)
        write_json(attempts / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '_' + uuid.uuid4().hex + '.json'), report)
        write_json(output / 'report.json', report)
        job.update(completed_utc=now(), GPU_caption_trial_running=False, training_running=False,
            GPU_caption_generation_running=False, full_development_caption_generation_running=False)
        write_json(output / 'job.json', job)
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN); lock.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', required=True); parser.add_argument('--protocol-sha256', required=True)
    parser.add_argument('--readiness'); parser.add_argument('--readiness-sha256')
    parser.add_argument('--stop-after-new-contexts', type=int, default=0,
        help='Bounded smoke only: checkpoint after at least this many new contexts at a GPU batch boundary')
    options = parser.parse_args()
    signal.signal(signal.SIGTERM, request_stop); signal.signal(signal.SIGINT, request_stop)
    raise SystemExit(run(options))
