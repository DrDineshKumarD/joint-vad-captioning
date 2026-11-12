"""Joint video reconstruction, captioning, and anomaly-detection baseline.

Videos are floating RGB tensors in [0, 1], shaped [B, 3, T, H, W].
The reconstruction decoder must be optimized on normal training clips only.
Detection uses a detached reconstruction error and *predicted* language features;
teacher-forced caption states never enter either detection classifier.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torchvision.models.video import Swin3D_T_Weights, swin3d_t


class RGBReconstructionDecoder(nn.Module):
    """Reconstruct a low-resolution RGB clip solely from encoder features."""

    def __init__(self, encoder_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        middle_dim = max(hidden_dim // 2, 16)
        final_dim = max(hidden_dim // 4, 8)
        self.project = nn.Sequential(
            nn.Conv3d(encoder_dim, hidden_dim, kernel_size=1), nn.GELU()
        )
        self.middle = nn.Sequential(
            nn.Conv3d(hidden_dim, middle_dim, kernel_size=3, padding=1), nn.GELU()
        )
        self.refine = nn.Sequential(
            nn.Conv3d(middle_dim, final_dim, kernel_size=3, padding=1), nn.GELU()
        )
        self.rgb = nn.Conv3d(final_dim, 3, kernel_size=3, padding=1)

    def forward(self, feature_volume: Tensor, output_size: tuple[int, int, int]) -> Tensor:
        time, height, width = output_size
        x = self.project(feature_volume)
        x = F.interpolate(
            x, size=(time, min(height, 16), min(width, 16)),
            mode="trilinear", align_corners=False,
        )
        x = self.middle(x)
        x = F.interpolate(
            x, size=(time, min(height, 32), min(width, 32)),
            mode="trilinear", align_corners=False,
        )
        x = self.refine(x)
        x = F.interpolate(x, size=output_size, mode="trilinear", align_corners=False)
        return self.rgb(x).sigmoid()


class JointVADModel(nn.Module):
    """A shared Video Swin encoder with reconstruction and language branches.

    ``weights='none'`` is the default and never downloads pretrained weights.
    ``weights='kinetics400'`` explicitly requests torchvision's generic action
    pretraining. No UCF/UCA-trained model or external captioner is loaded.

    The semantic branch performs differentiable autoregressive generation from
    BOS and visual memory. Each predicted token distribution supplies the next
    token embedding. Its detection features cannot access reference captions.
    The ordinary caption loss separately uses teacher forcing.
    """

    def __init__(
        self,
        model_config: dict[str, Any],
        vocab_size: int,
        pad_id: int = 0,
        bos_id: int = 1,
        eos_id: int = 2,
    ) -> None:
        super().__init__()
        self.model_config = dict(model_config)
        self.vocab_size = int(vocab_size)
        self.pad_id, self.bos_id, self.eos_id = int(pad_id), int(bos_id), int(eos_id)
        special_ids = {self.pad_id, self.bos_id, self.eos_id}
        if len(special_ids) != 3 or any(i < 0 or i >= vocab_size for i in special_ids):
            raise ValueError("PAD, BOS, and EOS must be distinct valid vocabulary IDs.")
        if vocab_size <= 3:
            raise ValueError("The vocabulary must contain at least one lexical token.")
        encoder_name = model_config.get("encoder_name", "swin3d_t")
        if encoder_name != "swin3d_t":
            raise ValueError("This baseline supports encoder_name='swin3d_t' only.")
        weight_name = str(model_config.get("weights", "none")).lower()
        if weight_name == "none":
            weights = None
        elif weight_name == "kinetics400":
            weights = Swin3D_T_Weights.KINETICS400_V1
        else:
            raise ValueError("weights must be 'none' or 'kinetics400'.")
        self.encoder = swin3d_t(weights=weights)
        encoder_dim = self.encoder.num_features
        # The classification head is unused; remove it from optimizer/checkpoints.
        self.encoder.head = nn.Identity()
        self.encoder.avgpool = nn.Identity()
        self.decoder_dim = int(model_config.get("decoder_dim", 256))
        decoder_heads = int(model_config.get("decoder_heads", 8))
        decoder_layers = int(model_config.get("decoder_layers", 2))
        decoder_ffn = int(model_config.get("decoder_ffn", 1024))
        dropout = float(model_config.get("dropout", 0.1))
        self.max_caption_tokens = int(model_config.get("max_caption_tokens", 48))
        self.semantic_steps = int(model_config.get("semantic_steps", 8))
        self.semantic_enabled = bool(model_config.get("semantic_enabled", True))
        self.activation_checkpointing = bool(model_config.get("activation_checkpointing", True))
        self.semantic_temperature = float(model_config.get("semantic_temperature", 1.0))
        # These options are disabled by default so completed v1 experiments keep
        # exactly their original parameter names and language-decoding behavior.
        embedding_std = model_config.get("language_embedding_std")
        self.language_embedding_std = None if embedding_std is None else float(embedding_std)
        self.normalize_caption_input = bool(model_config.get("normalize_caption_input", False))
        self.visual_prefix_scale = float(model_config.get("visual_prefix_scale", 0.0))
        if self.decoder_dim <= 0 or self.decoder_dim % decoder_heads:
            raise ValueError("decoder_dim must be positive and divisible by decoder_heads.")
        if decoder_layers < 1 or self.max_caption_tokens < 2:
            raise ValueError("At least one decoder layer and two caption tokens are required.")
        if not 1 <= self.semantic_steps < self.max_caption_tokens:
            raise ValueError("semantic_steps must be between 1 and max_caption_tokens - 1.")
        if self.semantic_temperature <= 0:
            raise ValueError("semantic_temperature must be positive.")
        if self.language_embedding_std is not None and (
            not math.isfinite(self.language_embedding_std) or self.language_embedding_std <= 0
        ):
            raise ValueError("language_embedding_std must be finite and positive when supplied.")
        if not math.isfinite(self.visual_prefix_scale) or self.visual_prefix_scale < 0:
            raise ValueError("visual_prefix_scale must be finite and nonnegative.")
        reconstruction_size = model_config.get("reconstruction_size", 64)
        if isinstance(reconstruction_size, int):
            self.reconstruction_size = (reconstruction_size, reconstruction_size)
        elif len(reconstruction_size) == 2:
            self.reconstruction_size = tuple(int(s) for s in reconstruction_size)
        else:
            raise ValueError("reconstruction_size must be an integer or [height, width].")
        if any(s < 1 for s in self.reconstruction_size):
            raise ValueError("Reconstruction dimensions must be positive.")

        self.register_buffer(
            "channel_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
        )
        self.register_buffer(
            "channel_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)
        )
        self.visual_projection = nn.Linear(encoder_dim, self.decoder_dim)
        self.visual_memory_norm = nn.LayerNorm(self.decoder_dim)
        self.reconstruction_decoder = RGBReconstructionDecoder(
            encoder_dim, int(model_config.get("reconstruction_hidden_dim", 128))
        )
        self.token_embedding = nn.Embedding(vocab_size, self.decoder_dim, padding_idx=pad_id)
        self.caption_position_embedding = nn.Embedding(self.max_caption_tokens, self.decoder_dim)
        self.caption_input_norm = (
            nn.LayerNorm(self.decoder_dim) if self.normalize_caption_input else nn.Identity()
        )
        layer = nn.TransformerDecoderLayer(
            d_model=self.decoder_dim, nhead=decoder_heads,
            dim_feedforward=decoder_ffn, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.caption_decoder = nn.TransformerDecoder(
            layer, num_layers=decoder_layers, norm=nn.LayerNorm(self.decoder_dim)
        )
        self.caption_output = nn.Linear(self.decoder_dim, vocab_size)
        self.semantic_norm = nn.LayerNorm(self.decoder_dim)
        classifier_dim = max(self.decoder_dim // 2, 32)
        self.visual_classifier = nn.Sequential(
            nn.LayerNorm(self.decoder_dim), nn.Linear(self.decoder_dim, classifier_dim),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(classifier_dim, 1),
        )
        self.fusion_classifier = nn.Sequential(
            nn.LayerNorm(2 * self.decoder_dim + 1),
            nn.Linear(2 * self.decoder_dim + 1, classifier_dim),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(classifier_dim, 1),
        )
        self._encoder_frozen = False
        self._trainable_stage = "joint"
        if self.language_embedding_std is not None:
            # Do not reset the encoder: it may already contain generic action
            # pretraining. Only the newly learned language embeddings change.
            nn.init.normal_(self.token_embedding.weight, std=self.language_embedding_std)
            nn.init.normal_(self.caption_position_embedding.weight, std=self.language_embedding_std)
            with torch.no_grad():
                self.token_embedding.weight[self.pad_id].zero_()

    def train(self, mode: bool = True) -> "JointVADModel":
        super().train(mode)
        if self._encoder_frozen:
            self.encoder.eval()
        return self

    def encode(self, video: Tensor) -> dict[str, Tensor]:
        """Keep the Swin spatiotemporal grid rather than its action-class head."""
        if video.ndim != 5 or video.shape[1] != 3 or not video.is_floating_point():
            raise ValueError("video must be floating RGB [B, 3, T, H, W] in [0, 1].")
        if min(video.shape[2:]) < 1:
            raise ValueError("Video temporal and spatial dimensions must be nonempty.")
        x = (video - self.channel_mean) / self.channel_std
        x = self.encoder.pos_drop(self.encoder.patch_embed(x))
        for stage in self.encoder.features:
            if self.activation_checkpointing and self.training and torch.is_grad_enabled() and not self._encoder_frozen:
                x = checkpoint(stage, x, use_reentrant=False)
            else:
                x = stage(x)
        features = self.encoder.norm(x)  # [B, T', H', W', C]
        feature_volume = features.permute(0, 4, 1, 2, 3).contiguous()
        memory = self.visual_memory_norm(self.visual_projection(features.flatten(1, 3)))
        return {
            "features": features,
            "feature_volume": feature_volume,
            "memory": memory,
            "pooled_visual": memory.mean(dim=1),
        }

    def reconstruction(self, encoded: dict[str, Tensor], video: Tensor) -> dict[str, Tensor]:
        """Differentiable MSE; callers must select normal training clips for loss."""
        output_size = (video.shape[2], *self.reconstruction_size)
        target = F.interpolate(video, size=output_size, mode="trilinear", align_corners=False)
        reconstructed = self.reconstruction_decoder(encoded["feature_volume"], output_size)
        # Float32 loss preserves small errors during mixed-precision training.
        error = (reconstructed.float() - target.float()).square().mean(dim=(1, 2, 3, 4))
        return {"reconstruction": reconstructed, "target": target, "error": error}

    def _decode_embeddings(
        self, encoded: dict[str, Tensor], token_embeddings: Tensor,
        padding_mask: Tensor | None = None,
    ) -> Tensor:
        length = token_embeddings.shape[1]
        if not 1 <= length <= self.max_caption_tokens:
            raise ValueError("Caption prefix length exceeds max_caption_tokens or is empty.")
        positions = torch.arange(length, device=token_embeddings.device)
        prefix = token_embeddings * math.sqrt(self.decoder_dim)
        prefix = prefix + self.caption_position_embedding(positions).unsqueeze(0)
        prefix = self.caption_input_norm(prefix)
        if self.visual_prefix_scale:
            # Derive the context from the same memory used by cross-attention.
            # Swapping or ablating memory must also swap or ablate this signal.
            pooled_context = encoded["memory"].mean(dim=1, keepdim=True)
            prefix = prefix + self.visual_prefix_scale * pooled_context
        causal_mask = torch.ones(length, length, dtype=torch.bool, device=prefix.device).triu(1)
        hidden = self.caption_decoder(
            prefix, encoded["memory"], tgt_mask=causal_mask,
            tgt_key_padding_mask=padding_mask,
        )
        return self.caption_output(hidden)

    def caption_logits(
        self, encoded: dict[str, Tensor], input_ids: Tensor,
        attention_mask: Tensor | None = None,
    ) -> Tensor:
        """Teacher-forced caption logits, used exclusively by the caption loss."""
        if input_ids.ndim != 2 or input_ids.shape[0] != encoded["memory"].shape[0]:
            raise ValueError("input_ids must have shape [video batch, caption prefix length].")
        if attention_mask is not None:
            if attention_mask.shape != input_ids.shape:
                raise ValueError("attention_mask must have the same shape as input_ids.")
            padding_mask = ~attention_mask.bool()
        else:
            padding_mask = input_ids.eq(self.pad_id)
        if padding_mask[:, 0].any():
            raise ValueError("Every caption prefix must start with a non-padding token, usually BOS.")
        return self._decode_embeddings(encoded, self.token_embedding(input_ids), padding_mask)

    def _generation_logits(self, logits: Tensor) -> Tensor:
        # Generation cannot emit PAD or restart at BOS. EOS remains a valid token.
        logits = logits.clone()
        logits[..., self.pad_id] = torch.finfo(logits.dtype).min
        logits[..., self.bos_id] = torch.finfo(logits.dtype).min
        return logits

    def _soft_semantic_rollout(self, encoded: dict[str, Tensor]) -> Tensor:
        """Differentiable free-running predictions, with no reference-caption input."""
        memory = encoded["memory"]
        batch = memory.shape[0]
        bos = torch.full((batch, 1), self.bos_id, dtype=torch.long, device=memory.device)
        prefix_embeddings = self.token_embedding(bos)
        semantic_sum = torch.zeros(batch, self.decoder_dim, device=memory.device, dtype=memory.dtype)
        alive = torch.ones(batch, 1, device=memory.device, dtype=memory.dtype)
        semantic_weight = torch.zeros_like(alive)
        for _ in range(self.semantic_steps):
            logits = self._generation_logits(self._decode_embeddings(encoded, prefix_embeddings)[:, -1])
            # Float32 probabilities are stable under autocast; cast for embedding matmul.
            probabilities = (logits.float() / self.semantic_temperature).softmax(dim=-1)
            predicted_embedding = probabilities.to(self.token_embedding.weight.dtype) @ self.token_embedding.weight
            predicted_embedding = predicted_embedding.to(memory.dtype)
            semantic_sum = semantic_sum + alive * predicted_embedding
            semantic_weight = semantic_weight + alive
            alive = alive * (1.0 - probabilities[:, self.eos_id:self.eos_id + 1].to(alive.dtype))
            prefix_embeddings = torch.cat((prefix_embeddings, predicted_embedding.unsqueeze(1)), dim=1)
        return self.semantic_norm(semantic_sum / semantic_weight.clamp_min(1e-6))

    def _detection_from_reconstruction(
        self, encoded: dict[str, Tensor], reconstructed: dict[str, Tensor],
    ) -> dict[str, Tensor]:
        pooled_visual = encoded["pooled_visual"]
        if self.semantic_enabled:
            semantic_features = self._soft_semantic_rollout(encoded)
        else:
            semantic_features = torch.zeros_like(pooled_visual)
        # Abnormal-bag classification must never teach the normal reconstruction decoder.
        reconstruction_error = reconstructed["error"].detach()
        fusion_inputs = torch.cat(
            (pooled_visual, semantic_features, reconstruction_error.unsqueeze(-1)), dim=-1
        )
        return {
            "fused_logits": self.fusion_classifier(fusion_inputs).squeeze(-1),
            "visual_logits": self.visual_classifier(pooled_visual).squeeze(-1),
            "reconstruction_error": reconstruction_error,
            "semantic_features": semantic_features,
        }

    def detection(self, encoded: dict[str, Tensor], video: Tensor) -> dict[str, Tensor]:
        """Clip scores using RGB reconstruction and predicted language, never GT text."""
        # No graph is needed for a reconstruction quantity detached from detection loss.
        with torch.no_grad():
            reconstructed = self.reconstruction(encoded, video)
        return self._detection_from_reconstruction(encoded, reconstructed)

    @torch.no_grad()
    def generate(self, encoded: dict[str, Tensor], max_tokens: int | None = None) -> dict[str, Tensor]:
        """Greedy inference; returned IDs exclude BOS and include the first EOS.

        Call model.eval() first for deterministic inference. Sequences shorter
        than their peers are padded after EOS. Semantic features here summarize
        the generated hard tokens; detection uses its differentiable soft rollout.
        """
        limit = self.max_caption_tokens - 1 if max_tokens is None else int(max_tokens)
        if not 1 <= limit < self.max_caption_tokens:
            raise ValueError("max_tokens must be between 1 and max_caption_tokens - 1.")
        memory = encoded["memory"]
        batch = memory.shape[0]
        prefix = torch.full((batch, 1), self.bos_id, dtype=torch.long, device=memory.device)
        finished = torch.zeros(batch, dtype=torch.bool, device=memory.device)
        generated: list[Tensor] = []
        for _ in range(limit):
            logits = self._generation_logits(self.caption_logits(encoded, prefix)[:, -1])
            token = logits.argmax(dim=-1)
            token = torch.where(finished, self.pad_id, token)
            generated.append(token)
            finished = finished | token.eq(self.eos_id)
            prefix = torch.cat((prefix, token.unsqueeze(-1)), dim=1)
            if finished.all():
                break
        token_ids = torch.stack(generated, dim=1)
        valid = token_ids.ne(self.pad_id).unsqueeze(-1)
        token_features = self.token_embedding(token_ids)
        semantic_features = self.semantic_norm(
            (token_features * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
        )
        return {"token_ids": token_ids, "semantic_features": semantic_features}

    def forward(self, video: Tensor, caption_input_ids: Tensor | None = None) -> dict[str, Tensor]:
        encoded = self.encode(video)
        reconstructed = self.reconstruction(encoded, video)
        outputs = self._detection_from_reconstruction(encoded, reconstructed)
        outputs.update(reconstructed)
        if caption_input_ids is not None:
            outputs["caption_logits"] = self.caption_logits(encoded, caption_input_ids)
        return outputs

    def set_trainable_stage(self, stage: str, freeze_encoder: bool = False) -> list[nn.Parameter]:
        """Set stage-specific gradients before constructing the stage optimizer.

        Reconstruction warmup trains encoder and RGB decoder on normal clips.
        Caption warmup trains encoder, visual projection, and language decoder.
        Joint training enables all branches; its reconstruction loss still uses
        a separate normal-only batch. ``freeze_encoder`` leaves Swin frozen.
        """
        aliases = {
            "warmup": "reconstruction", "reconstruction_warmup": "reconstruction",
            "caption_warmup": "caption",
        }
        stage = aliases.get(stage, stage)
        if stage not in {"reconstruction", "caption", "joint"}:
            raise ValueError("stage must be reconstruction, caption, or joint.")
        for parameter in self.parameters():
            parameter.requires_grad_(stage == "joint")
        active_modules: list[nn.Module] = []
        if stage == "reconstruction":
            active_modules = [self.encoder, self.reconstruction_decoder]
        elif stage == "caption":
            active_modules = [
                self.encoder, self.visual_projection, self.visual_memory_norm,
                self.token_embedding, self.caption_position_embedding,
                self.caption_input_norm, self.caption_decoder, self.caption_output,
            ]
        for module in active_modules:
            for parameter in module.parameters():
                parameter.requires_grad_(True)
        self._encoder_frozen = bool(freeze_encoder)
        if freeze_encoder:
            for parameter in self.encoder.parameters():
                parameter.requires_grad_(False)
            self.encoder.eval()
        else:
            self.encoder.train(self.training)
        self._trainable_stage = stage
        return [parameter for parameter in self.parameters() if parameter.requires_grad]
