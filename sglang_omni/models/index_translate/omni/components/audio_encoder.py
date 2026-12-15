# SPDX-License-Identifier: Apache-2.0
"""Audio tower plus connector component for Index-Translate-Omni."""

from __future__ import annotations

from typing import TypedDict

import torch
import torch.nn as nn
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoderConfig,
)
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoder,
)

from sglang_omni.models.index_translate.audio import (
    build_connector_from_state_dict,
    num_audio_tokens,
)
from sglang_omni.models.index_translate.checkpoint_omni import (
    prepare_split_views,
    read_json_object,
)
from sglang_omni.models.weight_loader import (
    load_module,
    load_weights_by_prefix,
    resolve_dtype,
)
from sglang_omni.utils import instantiate_module

AUDIO_TOWER_PREFIX = "audio_model."
CONNECTOR_PREFIX = "connector."


class AudioEncoderResult(TypedDict, total=False):
    audio_embeds: torch.Tensor
    audio_feature_lengths: torch.Tensor
    audio_output_lengths: torch.Tensor


def split_audio_clips(
    input_features: torch.Tensor,
    feature_attention_mask: torch.Tensor | None,
    audio_feature_lengths: torch.Tensor | None,
) -> tuple[list[torch.Tensor], list[int]]:
    """Split a single or padded batch of features into per-clip mel tensors.

    The official Index-Translate-Omni runtime encodes one recording at a time,
    while the Qwen3-Omni frontend can hand over a padded batch with a mask.
    Splitting here preserves the official per-recording result for both forms.
    """
    time_steps = int(input_features.shape[-1])
    mask = feature_attention_mask
    if mask is not None:
        mask = mask.to(device=input_features.device, dtype=torch.bool)
        if mask.ndim == 1:
            mask = mask.unsqueeze(0)
        elif mask.ndim != 2:
            raise ValueError("feature_attention_mask must be one or two dimensional")
        else:
            pass
    else:
        pass
    lengths = audio_feature_lengths
    if lengths is not None:
        lengths = lengths.to(device=input_features.device, dtype=torch.long).view(-1)
        if lengths.numel() == 0 or bool((lengths <= 0).any().item()):
            raise ValueError("audio_feature_lengths must contain positive lengths")
        else:
            pass
    else:
        pass

    if input_features.ndim == 3:
        batch_size = int(input_features.shape[0])
        if mask is not None:
            expected_mask_shape = (batch_size, time_steps)
            if tuple(mask.shape) != expected_mask_shape:
                raise ValueError(
                    "feature_attention_mask must match input_features batch and time "
                    f"dimensions {expected_mask_shape}, got {tuple(mask.shape)}"
                )
            else:
                pass
            mask_lengths = mask.sum(dim=1)
            if bool((mask_lengths <= 0).any().item()):
                raise ValueError(
                    "feature_attention_mask must contain at least one valid frame "
                    "per row"
                )
            else:
                pass
            if lengths is not None and not torch.equal(lengths, mask_lengths):
                raise ValueError(
                    "audio_feature_lengths must match feature_attention_mask sums"
                )
            else:
                pass
            clip_lengths = mask_lengths.tolist()
            clips = [
                input_features[index][:, mask[index]].contiguous()
                for index in range(batch_size)
            ]
        elif lengths is not None:
            if lengths.numel() != batch_size:
                raise ValueError(
                    "audio_feature_lengths must have one entry per input_features row"
                )
            else:
                pass
            if int(lengths.max().item()) > time_steps:
                raise ValueError(
                    "audio_feature_lengths cannot exceed input_features time dimension"
                )
            else:
                pass
            clip_lengths = lengths.tolist()
            clips = [
                input_features[index][:, : int(length)].contiguous()
                for index, length in enumerate(clip_lengths)
            ]
        else:
            clip_lengths = [time_steps] * batch_size
            clips = [input_features[index].contiguous() for index in range(batch_size)]
        return clips, [int(length) for length in clip_lengths]
    elif input_features.ndim == 2:
        if mask is not None:
            if mask.shape[0] != 1 or mask.shape[1] != time_steps:
                raise ValueError(
                    "2D input_features with feature_attention_mask needs a single "
                    "matching mask row"
                )
            else:
                pass
            if lengths is not None and int(lengths.sum().item()) != int(
                mask.sum().item()
            ):
                raise ValueError(
                    "audio_feature_lengths must match the feature_attention_mask sum"
                )
            else:
                pass
            if int(mask.sum().item()) <= 0:
                raise ValueError(
                    "feature_attention_mask must contain at least one valid frame"
                )
            else:
                pass
            clip = input_features[:, mask[0]].contiguous()
            return [clip], [int(mask.sum().item())]
        elif lengths is not None:
            total_length = int(lengths.sum().item())
            if total_length != time_steps:
                raise ValueError(
                    "concatenated 2D input_features must equal the sum of "
                    "audio_feature_lengths"
                )
            else:
                pass
            clips = list(torch.split(input_features, lengths.tolist(), dim=-1))
            return [clip.contiguous() for clip in clips], [
                int(length) for length in lengths.tolist()
            ]
        else:
            return [input_features.contiguous()], [time_steps]
    else:
        raise ValueError(
            f"input_features must be two or three dimensional, got {input_features.ndim}"
        )


def build_audio_config(
    config_data: dict[str, object]
) -> Qwen3OmniMoeAudioEncoderConfig:
    return Qwen3OmniMoeAudioEncoderConfig(**config_data)


class IndexOmniAudioEncoder(nn.Module):
    """AuT encoder and audio connector loaded from the audio component view."""

    def __init__(
        self,
        model_path: str,
        *,
        device: str = "cuda",
        dtype: str | torch.dtype | None = None,
    ) -> None:
        super().__init__()
        torch_dtype = resolve_dtype(dtype)
        views = prepare_split_views(model_path)
        config_data = read_json_object(views.audio / "config.json")
        audio_config = build_audio_config(config_data)
        tower = instantiate_module(Qwen3OmniMoeAudioEncoder, audio_config)
        self.audio_tower = load_module(
            tower,
            str(views.audio),
            prefix=AUDIO_TOWER_PREFIX,
            dtype=torch_dtype,
            device=device,
            strict=True,
        )
        connector_state = load_weights_by_prefix(
            str(views.audio),
            prefix=CONNECTOR_PREFIX,
            local_files_only=True,
        )
        self.connector = build_connector_from_state_dict(connector_state)
        self.connector = self.connector.to(device=device, dtype=torch_dtype)
        self.connector.eval()

    def forward(
        self,
        *,
        input_features: torch.Tensor,
        feature_attention_mask: torch.Tensor | None = None,
        audio_feature_lengths: torch.Tensor | None = None,
    ) -> AudioEncoderResult:
        clips, lengths = split_audio_clips(
            input_features,
            feature_attention_mask,
            audio_feature_lengths,
        )
        device = self.audio_tower.conv2d1.weight.device
        tower_dtype = self.audio_tower.conv2d1.weight.dtype
        with torch.no_grad():
            encoded_clips = []
            for clip, length in zip(clips, lengths):
                feature_lens = torch.tensor(
                    [length],
                    device=device,
                    dtype=torch.long,
                )
                encoded_clips.append(
                    self.audio_tower(
                        clip.to(device=device, dtype=tower_dtype),
                        feature_lens=feature_lens,
                    ).last_hidden_state
                )
            encoded = torch.cat(encoded_clips, dim=0)
            connector_parameter = next(self.connector.parameters())
            audio_embeds = self.connector(
                encoded.to(
                    device=connector_parameter.device,
                    dtype=connector_parameter.dtype,
                )
            )
        feature_lengths = torch.tensor(
            lengths,
            device=device,
            dtype=torch.long,
        )
        output_lengths = torch.tensor(
            [num_audio_tokens(length) for length in lengths],
            device=device,
            dtype=torch.long,
        )
        return {
            "audio_embeds": audio_embeds,
            "audio_feature_lengths": feature_lengths,
            "audio_output_lengths": output_lengths,
        }


__all__ = [
    "AudioEncoderResult",
    "IndexOmniAudioEncoder",
    "build_audio_config",
    "split_audio_clips",
]
