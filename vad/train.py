"""Staged normal reconstruction, caption supervision, and video-level MIL training."""
from __future__ import annotations

import argparse
import collections
import copy
import datetime
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torchvision.models.video import Swin3D_T_Weights
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from .data import CaptionDataset, DatasetBundle, DetectionBagDataset, NormalVideoDataset
from .model import JointVADModel
from .grounding import caption_nll, mismatch_caption_loss, negative_video_indices
from .operating_point import low_fpr_metrics
from .tokenizer import WordTokenizer
from .utils import (amp_dtype, atomic_torch_save, autocast_context, capture_rng,
                    clip_bag_logits, file_hash, fingerprint, load_checkpoint,
                    load_config, restore_rng, seed_everything, select_device, write_json)

STAGES = ('reconstruction', 'caption', 'joint')


def make_tokenizer(bundle, config):
    options = config.get('tokenizer', {})
    return WordTokenizer.build([r['caption'] for r in bundle.caption_train],
                               min_frequency=int(options.get('min_frequency', 2)),
                               max_vocab_size=int(options.get('max_vocab_size', 12000)))


def datasets(bundle, tokenizer, config, training):
    split = 'train' if training else 'val'
    kwargs = dict(video_config=config['video'], training=training, seed=int(config['seed']))
    result = {
        'normal': NormalVideoDataset(getattr(bundle, 'normal_' + split), **kwargs),
        'caption': CaptionDataset(getattr(bundle, 'caption_' + split), tokenizer, **kwargs),
        'detection': DetectionBagDataset(getattr(bundle, 'detection_' + split), **kwargs),
    }
    if not training and config.get('validation', {}).get('grounding_samples', 0):
        # One fixed reference per distinct validation video, independent of epoch
        # and model scores. Raw test references never enter this diagnostic.
        by_video = {}
        def key(row):
            return hashlib.sha256(('v2-grounding|' + row['annotation_id']).encode()).hexdigest()
        for row in bundle.caption_val:
            old = by_video.get(row['sample_id'])
            if old is None or key(row) < key(old):
                by_video[row['sample_id']] = row
        selected = sorted(by_video.values(), key=key)[:int(config['validation']['grounding_samples'])]
        result['grounding'] = CaptionDataset(selected, tokenizer, **kwargs)
    return result


def make_loaders(ds, config, device, epoch=0, training=False):
    options = config['training']
    workers = int(options.get('num_workers', 4))
    result = {}
    for index, (name, dataset) in enumerate(ds.items()):
        dataset.set_epoch(epoch)
        generator = torch.Generator().manual_seed(int(config['seed']) + epoch * 997 + index * 37)
        extra = dict(prefetch_factor=int(options.get('prefetch_factor', 2))) if workers else {}
        result[name] = DataLoader(dataset,
            batch_size=int(options.get(name + '_batch_size', 1)),
            shuffle=training, num_workers=workers, pin_memory=device.type == 'cuda',
            drop_last=False, generator=generator, persistent_workers=False, **extra)
    return result


class CyclingLoader:
    def __init__(self, loader):
        self.loader = loader
        self.iterator = iter(loader)

    def next(self):
        try:
            return next(self.iterator)
        except StopIteration:
            self.iterator = iter(self.loader)
            return next(self.iterator)


def caption_loss(model, batch, device, pad_id, config=None):
    video = batch['video'].to(device, non_blocking=True)
    tokens = batch['tokens'].to(device, non_blocking=True)
    encoded = model.encode(video)
    inputs = tokens[:, :-1]
    logits = model.caption_logits(encoded, inputs, attention_mask=inputs.ne(pad_id))
    targets = tokens[:, 1:]
    count = targets.ne(pad_id).sum()
    if not count:
        raise ValueError('Caption batch contains no target tokens.')
    loss = F.cross_entropy(logits.transpose(1, 2), targets, ignore_index=pad_id, reduction='sum') / count
    values = {'caption_ce': float(loss.detach()), 'caption_target_tokens': int(count),
              'caption_macro_nll': float(caption_nll(logits.detach(), targets, pad_id).mean())}
    options = (config or {}).get('grounding', {})
    weight = float(options.get('loss_weight', 0))
    if weight:
        mismatch, diagnostics = mismatch_caption_loss(model, encoded, inputs, targets,
            batch['sample_id'], pad_id, margin=float(options.get('margin', 0.2)), correct_logits=logits)
        loss = loss + weight * mismatch
        values.update(diagnostics)
    return loss, values


def accumulation_steps(config, stage):
    return int(config['training'].get('stage_accumulation_steps', {}).get(
        stage, config['training']['gradient_accumulation_steps']))


def optimizer_groups(model, config, stage):
    """Fine-tune a pretrained encoder more slowly than newly learned heads."""
    options = config['training']
    rate = float(options['learning_rates'][stage])
    multiplier = float(options.get('encoder_learning_rate_multiplier', 1.0))
    if multiplier == 1.0:
        # Keep original group count and parameter order for v1 resumes.
        return [{'params': [p for p in model.parameters() if p.requires_grad], 'lr': rate}]
    encoder_ids = {id(p) for p in model.encoder.parameters()}
    encoder = [p for p in model.parameters() if p.requires_grad and id(p) in encoder_ids]
    heads = [p for p in model.parameters() if p.requires_grad and id(p) not in encoder_ids]
    return ([{'params': heads, 'lr': rate, 'name': 'heads'}] if heads else []) + (
        [{'params': encoder, 'lr': rate * multiplier, 'name': 'encoder'}] if encoder else [])


def reconstruction_loss(model, batch, device):
    video = batch['video'].to(device, non_blocking=True)
    encoded = model.encode(video)
    result = model.reconstruction(encoded, video)
    loss = result['error'].mean()
    return loss, {'normal_reconstruction_mse': float(loss.detach())}


def detection_loss(model, batch, device, config):
    video = batch['video'].to(device, non_blocking=True)
    labels = batch['binary_label'].to(device, dtype=torch.float32, non_blocking=True).reshape(-1)
    batch_size, clips = video.shape[:2]
    flattened = video.flatten(0, 1)
    result = model.detection(model.encode(flattened), flattened)
    fused = result['fused_logits'].reshape(batch_size, clips)
    visual = result['visual_logits'].reshape(batch_size, clips)
    fraction = float(config['training'].get('mil_topk_fraction', 0.25))
    video_logits = clip_bag_logits(fused, fraction)
    visual_video_logits = clip_bag_logits(visual, fraction)
    mil = F.binary_cross_entropy_with_logits(video_logits.float(), labels)
    visual_mil = F.binary_cross_entropy_with_logits(visual_video_logits.float(), labels)
    probabilities = fused.float().sigmoid()
    smoothness = (probabilities[:, 1:] - probabilities[:, :-1]).square().mean() if clips > 1 else mil.new_zeros(())
    positive = probabilities[labels > 0.5]
    sparsity = positive.mean() if len(positive) else mil.new_zeros(())
    weights = config['loss_weights']
    loss = (float(weights['detection']) * mil + float(weights['visual_detection']) * visual_mil
            + float(weights.get('temporal_smoothness', 0)) * smoothness
            + float(weights.get('anomaly_sparsity', 0)) * sparsity)
    return loss, {'video_mil_bce': float(mil.detach()), 'visual_video_mil_bce': float(visual_mil.detach()),
                  'bag_smoothness': float(smoothness.detach()), 'bag_sparsity': float(sparsity.detach())}


def update_parameters(optimizer, scaler, parameters, max_grad_norm):
    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm,
                                         error_if_nonfinite=not scaler.is_enabled())
    previous_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    successful = not scaler.is_enabled() or scaler.get_scale() >= previous_scale
    optimizer.zero_grad(set_to_none=True)
    return successful, float(norm.detach())


def train_epoch(model, stage, loaders, optimizer, scaler, scheduler, config, device, dtype,
                writer, global_step, max_steps=None):
    model.train()
    accumulation = accumulation_steps(config, stage)
    primary = 'normal' if stage == 'reconstruction' else ('caption' if stage == 'caption' else 'detection')
    primary_loader = loaders[primary]
    primary_iterator = iter(primary_loader)
    auxiliary = {k: CyclingLoader(v) for k,v in loaders.items() if k in ('normal', 'caption') and k != primary and stage == 'joint'}
    micro_batches = len(primary_loader)
    requested = config['training'].get('steps_per_epoch', {}).get(stage)
    if requested:
        micro_batches = min(micro_batches, int(requested))
    if max_steps:
        micro_batches = min(micro_batches, int(max_steps) * accumulation)
    sums, observations = collections.Counter(), collections.Counter()
    task_examples = collections.Counter()
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer.zero_grad(set_to_none=True)
    processed, successful_updates, skipped_updates = 0, 0, 0
    # Divide by the ACTUAL final window size, so a short tail is not underweighted.
    while processed < micro_batches:
        window = min(accumulation, micro_batches - processed)
        for _ in range(window):
            batch = next(primary_iterator)
            jobs = [(primary, batch)]
            if stage == 'joint':
                jobs.extend((task, auxiliary[task].next()) for task in ('normal', 'caption'))
            for task, task_batch in jobs:
                with autocast_context(device, dtype):
                    if task == 'normal':
                        raw_loss, values = reconstruction_loss(model, task_batch, device)
                        weight = 1.0 if stage == 'reconstruction' else float(config['loss_weights']['reconstruction'])
                    elif task == 'caption':
                        raw_loss, values = caption_loss(model, task_batch, device, model.pad_id, config)
                        weight = 1.0 if stage == 'caption' else float(config['loss_weights']['caption'])
                    else:
                        raw_loss, values = detection_loss(model, task_batch, device, config)
                        weight = 1.0
                    objective = raw_loss * weight / window
                if not torch.isfinite(objective):
                    raise RuntimeError(f'Nonfinite {task} loss; no optimizer update was applied.')
                scaler.scale(objective).backward()
                task_examples[task] += int(task_batch['video'].shape[0])
                for key,value in values.items():
                    sums[key] += value
                    observations[key] += 1
                # Release each task's graph before the next task to reduce peak VRAM.
                del objective, raw_loss
            processed += 1
        successful, gradient_norm = update_parameters(optimizer, scaler, parameters,
                                                       float(config['training']['max_grad_norm']))
        if successful:
            successful_updates += 1
            global_step += 1
            scheduler.step()
        else:
            skipped_updates += 1
        writer.add_scalar(f'{stage}/gradient_norm', gradient_norm, global_step)
        writer.add_scalar(f'{stage}/learning_rate', optimizer.param_groups[0]['lr'], global_step)
        if successful_updates % int(config['training'].get('print_every_updates', 20)) == 0:
            print(json.dumps({'stage':stage, 'micro_batches':processed, 'optimizer_updates':successful_updates,
                              'global_step':global_step, 'losses':{k:round(sums[k]/observations[k],5) for k in sums}}), flush=True)
    return {'losses':{k:sums[k]/observations[k] for k in sums}, 'micro_batches':processed,
            'optimizer_updates':successful_updates,'skipped_amp_updates':skipped_updates,
            'task_examples_seen':dict(task_examples)}, global_step


@torch.no_grad()
def validate_grounding(model, loader, config, device, dtype, tokenizer, max_batches=None):
    model.eval()
    correct_losses, wrong_losses, generated, examples = [], [], [], []
    for index, batch in enumerate(loader):
        if max_batches is not None and index >= int(max_batches):
            break
        video = batch['video'].to(device, non_blocking=True)
        tokens = batch['tokens'].to(device, non_blocking=True)
        inputs, targets = tokens[:, :-1], tokens[:, 1:]
        indices, valid = negative_video_indices(batch['sample_id'], targets)
        with autocast_context(device, dtype):
            encoded = model.encode(video)
            correct = model.caption_logits(encoded, inputs, attention_mask=inputs.ne(model.pad_id))
            shuffled = {key: value[indices] if torch.is_tensor(value) and value.ndim and
                        value.shape[0] == len(tokens) else value for key, value in encoded.items()}
            wrong = model.caption_logits(shuffled, inputs, attention_mask=inputs.ne(model.pad_id))
            output = model.generate(encoded, max_tokens=int(config['validation'].get('greedy_max_tokens', 32)))
        correct_losses.extend(caption_nll(correct, targets, model.pad_id)[valid].float().cpu().tolist())
        wrong_losses.extend(caption_nll(wrong, targets, model.pad_id)[valid].float().cpu().tolist())
        texts = [tokenizer.decode(row) for row in output['token_ids'].cpu().tolist()]
        generated.extend(texts)
        examples.extend({'sample_id': sid, 'caption': text} for sid, text in zip(batch['sample_id'], texts))
    if not correct_losses:
        raise ValueError('Grounding validation requires distinct-video, distinct-caption negative pairs.')
    delta = np.asarray(wrong_losses) - np.asarray(correct_losses)
    thresholds = config['validation']
    result = {'videos_evaluated': len(generated), 'valid_mismatched_pairs': len(delta),
              'correct_caption_nll': float(np.mean(correct_losses)),
              'shuffled_caption_nll': float(np.mean(wrong_losses)),
              'shuffle_ce_increase': float(delta.mean()),
              'fraction_correct_better': float(np.mean(delta > 0)),
              'distinct_greedy_captions': len(set(generated)),
              'most_common_captions': collections.Counter(generated).most_common(5),
              'generated_examples': examples,
              'limitation': 'Conditioning and collapse diagnostic, not semantic correctness or localization accuracy.'}
    result['collapse_check_passed'] = (result['distinct_greedy_captions'] >= int(thresholds.get('minimum_distinct_captions', 8))
        and result['shuffle_ce_increase'] >= float(thresholds.get('minimum_shuffle_ce_increase', 0.02)))
    return result


@torch.no_grad()
def validate(model, stage, loaders, config, device, dtype, max_batches=None, tokenizer=None):
    model.eval()
    metrics = {'split':'validation', 'frame_level_metrics_computed':False}
    names = ['normal'] if stage == 'reconstruction' else (['caption'] if stage == 'caption' else ['normal','caption','detection'])
    predictions, labels, sample_ids, visual_predictions = [], [], [], []
    for task in names:
        total, count = 0.0, 0
        for index,batch in enumerate(loaders[task]):
            if max_batches is not None and index >= int(max_batches):
                break
            with autocast_context(device,dtype):
                if task == 'normal':
                    loss,_ = reconstruction_loss(model,batch,device)
                elif task == 'caption':
                    loss,caption_values = caption_loss(model,batch,device,model.pad_id)
                    if config.get('validation', {}).get('caption_ce_aggregation') == 'per_caption':
                        loss = caption_values['caption_macro_nll']
                else:
                    video = batch['video'].to(device,non_blocking=True)
                    b,k = video.shape[:2]
                    video = video.flatten(0,1)
                    result = model.detection(model.encode(video),video)
                    fraction = float(config['training']['mil_topk_fraction'])
                    fused_logits, visual_logits = result['fused_logits'], result['visual_logits']
                    if config.get('validation', {}).get('score_precision') == 'float32':
                        fused_logits, visual_logits = fused_logits.float(), visual_logits.float()
                    scores = clip_bag_logits(fused_logits.reshape(b,k),fraction).sigmoid()
                    visual_scores = clip_bag_logits(visual_logits.reshape(b,k),fraction).sigmoid()
                    predictions.extend(scores.float().cpu().tolist())
                    visual_predictions.extend(visual_scores.float().cpu().tolist())
                    labels.extend(batch['binary_label'].reshape(-1).int().tolist())
                    sample_ids.extend(batch['sample_id'])
                    continue
            n = int(batch['video'].shape[0])
            total += float(loss) * n
            count += n
        if task != 'detection':
            metrics['normal_reconstruction_mse' if task == 'normal' else 'caption_teacher_forced_ce'] = total/count if count else None
            metrics[task + '_examples_evaluated'] = count
    if 'detection' in names:
        metrics['detection_videos_evaluated'] = len(labels)
        metrics['binary_label_counts'] = dict(collections.Counter(labels))
        if len(set(labels)) == 2:
            metrics['video_roc_auc'] = float(roc_auc_score(labels,predictions))
            metrics['video_average_precision'] = float(average_precision_score(labels,predictions))
            metrics['visual_only_video_roc_auc'] = float(roc_auc_score(labels,visual_predictions))
            if config.get('validation', {}).get('max_false_positive_rate') is not None:
                metrics['low_false_alarm_operating_point'] = low_fpr_metrics(labels, predictions,
                    float(config['validation']['max_false_positive_rate']))
        else:
            metrics['video_roc_auc'] = None
            metrics['video_average_precision'] = None
            metrics['metric_limitation'] = 'The validation subset contains one class; ROC AUC and AP comparison are not computed.'
        metrics['video_predictions'] = [{'sample_id':i,'binary_label':y,'anomaly_score':p,'visual_only_score':v}
                                        for i,y,p,v in zip(sample_ids,labels,predictions,visual_predictions)]
    metrics['caption_validation_protocol'] = 'Teacher-forced CE within supplied validation caption intervals; no claim of dense caption or event localization metrics.'
    if stage in ('caption', 'joint') and 'grounding' in loaders:
        if tokenizer is None:
            raise ValueError('Grounding validation requires the training-only tokenizer.')
        metrics['caption_grounding'] = validate_grounding(model, loaders['grounding'], config,
                                                          device, dtype, tokenizer, max_batches)
    return metrics


def selection_value(stage, metrics, config=None):
    if stage == 'joint':
        if (config or {}).get('validation', {}).get('selection') == 'low_false_alarm':
            point = metrics.get('low_false_alarm_operating_point')
            if point is not None:
                required = (config or {}).get('validation', {}).get('joint_caption_eligibility_required', False)
                eligible = int(not required or metrics.get('caption_grounding', {}).get('collapse_check_passed', False))
                return (eligible, point['recall'], point['standardized_partial_auc'], metrics['video_roc_auc']), \
                    'caption_eligibility_then_recall_at_fpr_cap_then_partial_auc_then_auc', 'maximize'
        value = metrics.get('video_roc_auc')
        if value is not None:
            return value, 'video_roc_auc', 'maximize'
        # Quick runs may sample one validation class. Never report a fake AUC.
        value = metrics.get('caption_teacher_forced_ce')
        return -value if value is not None else -math.inf, 'negative_caption_ce_partial_validation', 'maximize'
    key = 'normal_reconstruction_mse' if stage == 'reconstruction' else 'caption_teacher_forced_ce'
    value = metrics.get(key)
    if stage == 'caption' and 'caption_grounding' in metrics:
        return (int(metrics['caption_grounding']['collapse_check_passed']), -value), \
            'collapse_check_then_negative_caption_ce', 'maximize'
    return -value if value is not None else -math.inf, key, 'minimize'


def checkpoint_payload(model, optimizer, scaler, scheduler, config, bundle_hash,
                       tokenizer_dict, stage, epoch, global_step, best_value, completed, pretraining):
    return {'format_version':1, 'purpose':config.get('purpose','research'),
        'model':model.state_dict(), 'optimizer':optimizer.state_dict(),
        'scaler':scaler.state_dict(), 'scheduler':scheduler.state_dict(),
        'config':config,'config_sha256':fingerprint(config), 'split_package_sha256':bundle_hash,
        'tokenizer':tokenizer_dict,'stage':stage,'epoch_completed':epoch,
        'encoder_pretraining':pretraining,
        'global_step':global_step,'best_selection_value':best_value,
        'completed_stages':completed.copy(),'rng':capture_rng(),
        'resume_boundary':'completed_epoch_only','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}


def enforce_final_joint_eligibility(run, config, completed):
    if (not config.get('validation', {}).get('joint_caption_eligibility_required', False)
            or completed.get('joint', 0) < int(config['training']['epochs']['joint'])):
        return
    selected = load_checkpoint(run / 'checkpoints/best_joint.pt')
    epoch = selected['epoch_completed']
    metrics = json.loads((run / 'validation' / f'joint_epoch_{epoch:03d}.json').read_text())
    eligible = metrics['caption_grounding']['collapse_check_passed']
    write_json(run / 'joint_selection_status.json', {'selected_epoch': epoch,
        'caption_eligible': eligible, 'test_evaluation_performed': False})
    if not eligible:
        raise RuntimeError('No joint checkpoint passed the predeclared caption-conditioning check; '
                           'this experiment is not a successful grounded-caption model.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path(__file__).resolve().parents[1]/'configs/train.yaml')
    parser.add_argument('--stage',choices=(*STAGES,'all'),default='all')
    parser.add_argument('--device',choices=['cuda','cpu'])
    parser.add_argument('--run-name',default=None)
    parser.add_argument('--resume',type=Path,help='Resume this run at its last completed epoch.')
    parser.add_argument('--init-checkpoint',type=Path,help='Initialize model weights in a NEW run; do not restore optimizer.')
    parser.add_argument('--max-steps',type=int,help='Cap optimizer windows per epoch for a short verification run.')
    parser.add_argument('--max-val-batches',type=int,help='Use a partial validation check; do not report it as the full benchmark.')
    args = parser.parse_args(argv)
    if args.resume and args.init_checkpoint:
        parser.error('--resume and --init-checkpoint are mutually exclusive.')
    if args.max_steps is not None and args.max_steps < 1:
        parser.error('--max-steps must be positive.')
    if args.max_val_batches is not None and args.max_val_batches < 1:
        parser.error('--max-val-batches must be positive.')
    config = load_config(args.config)
    config['execution_limits'] = {'max_optimizer_windows_per_epoch':args.max_steps,
                                  'max_validation_batches':args.max_val_batches}
    if int(config['video'].get('max_caption_length',64)) > int(config['model'].get('max_caption_tokens',64)):
        raise ValueError('video.max_caption_length must not exceed model.max_caption_tokens.')
    if int(config['training'].get('gradient_accumulation_steps',0)) < 1:
        raise ValueError('gradient_accumulation_steps must be positive.')
    if any(accumulation_steps(config, stage) < 1 for stage in STAGES):
        raise ValueError('Stage accumulation steps must be positive.')
    if not 0 < float(config['training'].get('encoder_learning_rate_multiplier', 1)) <= 1:
        raise ValueError('Encoder learning rate multiplier must be in (0, 1].')
    device = select_device(args.device or config['training']['device'])
    dtype = amp_dtype(device, config['training'].get('precision','auto'))
    seed_everything(int(config['seed']),bool(config['training'].get('deterministic',True)))
    bundle = DatasetBundle(config)
    split_hash = file_hash(Path(config['dataset']['split_root'])/'package_hashes.json')
    proposed_tokenizer = make_tokenizer(bundle,config)
    output_root = Path(config['output_root'])
    if args.resume:
        checkpoint = load_checkpoint(args.resume)
        run = args.resume.resolve().parent.parent
        if checkpoint['config_sha256'] != fingerprint(config) or checkpoint['split_package_sha256'] != split_hash:
            raise ValueError('Resume requires exactly the same configuration and split package.')
        tokenizer = WordTokenizer.load(run/'tokenizer.json')
        if tokenizer.vocabulary != proposed_tokenizer.vocabulary or tokenizer.fit_metadata != proposed_tokenizer.fit_metadata:
            raise ValueError('Training vocabulary changed; start a new run.')
    else:
        run_name = args.run_name or datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        if Path(run_name).name != run_name or run_name in ('.','..'):
            raise ValueError('Run name must be a single directory name.')
        run = output_root/run_name
        run.mkdir(parents=True,exist_ok=False)
        tokenizer = proposed_tokenizer
        tokenizer.save(run/'tokenizer.json')
        checkpoint = load_checkpoint(args.init_checkpoint) if args.init_checkpoint else None
    tokenizer_dict = json.loads((run/'tokenizer.json').read_text())
    if checkpoint and checkpoint['tokenizer'] != tokenizer_dict:
        raise ValueError('Checkpoint vocabulary/provenance differs from current training-only vocabulary.')
    if checkpoint and checkpoint['split_package_sha256'] != split_hash:
        raise ValueError('Checkpoint was trained with a different split package; do not warm-start this protocol from it.')
    if args.init_checkpoint and config.get('purpose','research') == 'research' and checkpoint.get('purpose') != 'research':
        raise ValueError('Verification checkpoints are not research initializations; start from scratch or reviewed research weights.')
    constructor_config = copy.deepcopy(config['model'])
    torch.hub.set_dir(str(Path(__file__).resolve().parents[1]/'cache/torch/hub'))
    if checkpoint:
        constructor_config['weights'] = 'none'  # A checkpoint supplies weights; no second network download.
    model = JointVADModel(constructor_config,tokenizer.vocab_size,tokenizer.pad_id,tokenizer.bos_id,tokenizer.eos_id).to(device)
    if checkpoint:
        model.load_state_dict(checkpoint['model'],strict=True)
    if args.resume:
        restore_rng(checkpoint['rng'])
    if checkpoint:
        pretraining = checkpoint.get('encoder_pretraining', {'source':checkpoint['config']['model']['weights'],
                       'recorded_in_parent_config':True})
    elif config['model']['weights'] == 'kinetics400':
        weight_enum = Swin3D_T_Weights.KINETICS400_V1
        weight_file = Path(torch.hub.get_dir())/'checkpoints'/Path(urlparse(weight_enum.url).path).name
        pretraining = {'source':'kinetics400','weights_enum':'Swin3D_T_Weights.KINETICS400_V1',
                       'url':weight_enum.url,'file_sha256':file_hash(weight_file),
                       'UCF_UCA_finetuned_checkpoint':False,'external_pretraining_overlap_audited':False}
    else:
        pretraining = {'source':'none','UCF_UCA_finetuned_checkpoint':False}
    global_step = checkpoint['global_step'] if args.resume else 0
    completed = checkpoint['completed_stages'].copy() if args.resume else {}
    train_ds = datasets(bundle,tokenizer,config,True)
    val_ds = datasets(bundle,tokenizer,config,False)
    if not args.resume:
        (run/'configuration.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    provenance = {'config_sha256':fingerprint(config),'split_package_sha256':split_hash,
                  'seed':config['seed'],'device':str(device),'purpose':config.get('purpose','research'),
                  'pretrained_encoder':pretraining,
                  'caption_vocabulary_fit':'train_supervision captions only',
                  'human_caption_input_to_detector':False,'frame_level_ground_truth_parsed':False,
                  'test_reference_targets_parsed':False,'test_targets_used_in_optimization':False,
                  'parent_checkpoint_sha256':file_hash(args.resume or args.init_checkpoint) if checkpoint else None,
                  'model_parameter_count':sum(p.numel() for p in model.parameters()),
                  'packages':{n:importlib.metadata.version(n) for n in ['torch','torchvision','av','numpy']},
                  'partial_training':args.max_steps is not None, 'partial_validation':args.max_val_batches is not None,
                  'validation_labels':'video_level_only','caption_metric':'teacher_forced_cross_entropy',
                  'resume_boundary':'epoch','configuration':config}
    # Preserve the precise implementation used by every new experiment, including
    # changes that will be made after this process starts.
    source_root = Path(__file__).resolve().parents[1]
    source_hashes = {}
    for directory in ('vad', 'scripts', 'configs', 'tests'):
        for source in sorted((source_root / directory).glob('*.py' if directory != 'configs' else '*.yaml')):
            relative = source.relative_to(source_root)
            destination = run / 'source_snapshot' / relative
            if not args.resume:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(source.read_bytes())
            if destination.exists():
                source_hashes[str(relative)] = file_hash(destination)
                if args.resume and source.suffix == '.py' and file_hash(source) != source_hashes[str(relative)]:
                    raise ValueError(f'Runtime code changed since this run began: {relative}; start a new experiment.')
    provenance['source_snapshot_sha256'] = source_hashes
    protocol_source = config.get('experiment_protocol')
    if protocol_source:
        protocol_path = run / 'experiment_protocol.txt'
        if not args.resume:
            protocol_path.write_bytes(Path(protocol_source).read_bytes())
        provenance['experiment_protocol_sha256'] = file_hash(protocol_path)
    provenance['determinism_note'] = ('Fixed seeds and deterministic settings are requested; '
        'CUDA operations without deterministic implementations warn rather than fail, so bitwise GPU reruns are not promised.')
    write_json(run/'provenance.json',provenance)
    stages = STAGES if args.stage == 'all' else (args.stage,)
    writer = SummaryWriter(str(run/'tensorboard'))
    history_path = run/'history.jsonl'
    try:
        for stage in stages:
            epochs = int(config['training']['epochs'][stage])
            if completed.get(stage,0) >= epochs:
                # The following stage should begin from the selected warm-up model.
                best_path = run/'checkpoints'/f'best_{stage}.pt'
                if best_path.exists() and args.stage == 'all' and checkpoint and checkpoint['stage'] == stage:
                    model.load_state_dict(load_checkpoint(best_path)['model'])
                continue
            if stage == 'joint' and config.get('validation', {}).get('require_caption_grounding_before_joint', False):
                # Recheck on every entry, including resume after a failed gate
                # and explicit --stage joint. A completed warmup alone is not
                # evidence that its captions passed the conditioning check.
                continuing_joint = (args.resume and checkpoint['stage'] == 'joint'
                                    and checkpoint['epoch_completed'] > 0)
                if continuing_joint:
                    # A later joint epoch may temporarily degrade captions; its
                    # saved warmup-entry evidence remains the admission check.
                    gate = json.loads((run / 'joint_entry_caption_gate.json').read_text())
                else:
                    gate = validate_grounding(model, make_loaders(val_ds, config, device, 0, False)['grounding'],
                        config, device, dtype, tokenizer, args.max_val_batches)
                    write_json(run / 'joint_entry_caption_gate.json', gate)
                if not gate['collapse_check_passed']:
                    raise RuntimeError('Joint training requires a passed validation caption-conditioning check; '
                                       'see joint_entry_caption_gate.json.')
            freeze = bool(config['training'].get('freeze_encoder',{}).get(stage,False))
            model.set_trainable_stage(stage,freeze_encoder=freeze)
            parameters = [p for p in model.parameters() if p.requires_grad]
            options = config['training']
            optimizer = torch.optim.AdamW(optimizer_groups(model, config, stage),lr=float(options['learning_rates'][stage]),
                                          weight_decay=float(options.get('weight_decay',0.01)))
            batch_count = math.ceil(len(train_ds['normal' if stage == 'reconstruction' else ('caption' if stage == 'caption' else 'detection')]) /
                                    int(options.get(('normal' if stage == 'reconstruction' else ('caption' if stage == 'caption' else 'detection'))+'_batch_size',1)))
            requested = options.get('steps_per_epoch',{}).get(stage)
            if requested: batch_count = min(batch_count,int(requested))
            if args.max_steps: batch_count = min(batch_count,args.max_steps*accumulation_steps(config, stage))
            updates_per_epoch = math.ceil(batch_count/accumulation_steps(config, stage))
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=max(1,updates_per_epoch*epochs),eta_min=float(options.get('min_learning_rate',1e-7)))
            scaler = torch.amp.GradScaler('cuda',enabled=dtype == torch.float16 and device.type == 'cuda')
            start_epoch = 0
            best_value = None
            if args.resume and checkpoint and checkpoint['stage'] == stage:
                optimizer.load_state_dict(checkpoint['optimizer'])
                scheduler.load_state_dict(checkpoint['scheduler'])
                scaler.load_state_dict(checkpoint['scaler'])
                start_epoch = int(checkpoint['epoch_completed'])
                best_value = checkpoint['best_selection_value']
            for epoch in range(start_epoch,epochs):
                loaders = make_loaders(train_ds,config,device,epoch,True)
                train_result,global_step = train_epoch(model,stage,loaders,optimizer,scaler,scheduler,config,
                                                       device,dtype,writer,global_step,args.max_steps)
                del loaders
                metrics = validate(model,stage,make_loaders(val_ds,config,device,epoch,False),config,device,dtype,args.max_val_batches,tokenizer)
                value,selection_metric,direction = selection_value(stage,metrics,config)
                improved = best_value is None or value > best_value
                if improved: best_value = value
                completed[stage] = epoch+1
                payload = checkpoint_payload(model,optimizer,scaler,scheduler,config,split_hash,
                                             tokenizer_dict,stage,epoch+1,global_step,best_value,completed,pretraining)
                atomic_torch_save(payload,run/'checkpoints/last.pt')
                if improved: atomic_torch_save(payload,run/'checkpoints'/f'best_{stage}.pt')
                write_json(run/'validation'/f'{stage}_epoch_{epoch+1:03d}.json',metrics)
                entry = {'stage':stage,'epoch':epoch+1,'global_step':global_step,'training':train_result,
                         'validation':{k:({a:b for a,b in v.items() if a != 'generated_examples'}
                             if k == 'caption_grounding' else v) for k,v in metrics.items() if k != 'video_predictions'},
                         'selection_metric':selection_metric,'selection_direction':direction,'selected_as_best':improved}
                with history_path.open('a') as stream: stream.write(json.dumps(entry,allow_nan=False)+'\n')
                for name,value in train_result['losses'].items(): writer.add_scalar(f'{stage}/train/{name}',value,epoch+1)
                for name,value in metrics.items():
                    if isinstance(value,(float,int)) and not isinstance(value,bool): writer.add_scalar(f'{stage}/validation/{name}',value,epoch+1)
                writer.flush()
                print(json.dumps({'run':str(run),'stage':stage,'epoch':epoch+1,'global_step':global_step,
                                  'training':train_result,'validation':entry['validation'],'best_updated':improved}),flush=True)
            best_path = run/'checkpoints'/f'best_{stage}.pt'
            if best_path.is_file(): model.load_state_dict(load_checkpoint(best_path)['model'],strict=True)
            if stage == 'caption' and config.get('validation', {}).get('require_caption_grounding_before_joint', False):
                # Assess the selected warm-up, not the final epoch's weights.
                selected_metrics = validate_grounding(model, make_loaders(val_ds, config, device, 0, False)['grounding'],
                    config, device, dtype, tokenizer, args.max_val_batches)
                write_json(run / 'caption_stage_gate.json', selected_metrics)
                if not selected_metrics['collapse_check_passed']:
                    raise RuntimeError('Caption warmup did not pass the predeclared validation conditioning/collapse check; '
                                       'joint training was not started. See caption_stage_gate.json.')
        # Runs resumed after their last epoch must satisfy the same terminal
        # check; skipping a completed stage must never turn failure into success.
        enforce_final_joint_eligibility(run, config, completed)
        write_json(run/'completion.json',{'completed_stages':completed,'global_step':global_step,
                                          'purpose':config.get('purpose','research'),'test_evaluation_performed':False})
    finally:
        writer.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
