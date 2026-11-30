"""Wrapper for Inkling2Loop models exposing per-pass, per-layer hidden states and coda-lens."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForMultimodalLM, AutoTokenizer
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    create_causal_mask,
    create_recurrent_attention_mask,
    create_sliding_window_causal_mask,
    get_relative_distance,
)


@dataclass
class LoopedForwardOutputs:
    """Outputs from a batched or single forward pass across P passes.

    All hidden-state tensors hold only the last prompt token `[:, -1, :]`.
    """

    final_logits: torch.Tensor  # (B, V) float32
    visit_labels_by_pass: dict[int, list[str]]  # P -> list of 6 + 12*P + 6 visit labels
    visit_hidden_by_pass: dict[int, torch.Tensor]  # P -> (B, n_visits, D)
    coda_pass_labels: list[str]  # ['after_pass1', ..., f'after_pass{max_P}']
    coda_hidden_normed: torch.Tensor  # (B, max_P, D)


def load_looped_model_and_tokenizer(
    model_id: str,
    num_passes: int | None = None,
    hf_token: str | None = None,
    offload_folder: str = "/content/offload",
):
    """Load an Inkling2Loop multimodal model at native/bf16 precision without extra quantization."""
    tokenizer = AutoTokenizer.from_pretrained(model_id, token=hf_token)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    load_kwargs: dict[str, Any] = {
        "token": hf_token,
        "dtype": torch.bfloat16,
        "device_map": "auto",
    }
    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if vram_gb < 32.0:
            os.makedirs(offload_folder, exist_ok=True)
            gpu_budget_gib = max(8, int(vram_gb) - 3)
            load_kwargs["max_memory"] = {0: f"{gpu_budget_gib}GiB", "cpu": "46GiB"}
            load_kwargs["offload_folder"] = offload_folder

    if num_passes is not None:
        load_kwargs["text_config"] = {"loop_num_passes": int(num_passes)}

    model = AutoModelForMultimodalLM.from_pretrained(model_id, **load_kwargs)
    model.eval()
    return model, tokenizer


def _module_device(mod: torch.nn.Module, fallback: torch.device) -> torch.device:
    """Return execution/parameter device for a potentially offloaded module."""
    hook = getattr(mod, "_hf_hook", None)
    if hook is not None and getattr(hook, "execution_device", None) is not None:
        return torch.device(hook.execution_device)
    for p in mod.parameters():
        if p.device.type != "meta":
            return p.device
    return fallback


class LoopedInklingWrapper:
    """Exposes every prelude, core (per-pass), and coda state and runs coda-lens after any pass."""

    def __init__(self, model) -> None:
        self.model = model
        self.lm = model.model.language_model
        self.config = self.lm.config
        self.lm_head = model.lm_head
        self.logit_softcap = model.logit_softcap

        self.loop_start: int = int(self.config.loop_layer_index_start)
        self.loop_end: int = int(self.config.loop_layer_index_end)
        self.num_hidden_layers: int = int(self.config.num_hidden_layers)

        # Precompute row-norm rescaled lm_head weight for the norm-control lens.
        # Under accelerate CPU offload, lm_head.weight sits on 'meta' while its tensor
        # lives in lm_head._hf_hook.weights_map['weight'].
        with torch.no_grad():
            lm_dev = _module_device(self.lm_head, torch.device("cpu"))
            w_param = self.lm_head.weight
            offloaded_to_cpu = False
            if w_param.device.type != "meta":
                w_raw = w_param.detach()
            else:
                hook = getattr(self.lm_head, "_hf_hook", None)
                wmap = getattr(hook, "weights_map", None) if hook is not None else None
                w_raw = None
                if wmap is not None:
                    if "weight" in wmap:
                        w_raw = wmap["weight"].detach()
                    else:
                        for k in wmap.keys():
                            if str(k).endswith("weight"):
                                w_raw = wmap[k].detach()
                                break
                if w_raw is None or w_raw.device.type == "meta":
                    raise RuntimeError("lm_head.weight was offloaded to meta/disk; keep lm_head in CPU RAM or GPU.")
                offloaded_to_cpu = True

            w = w_raw.float()
            row_norms = w.norm(dim=-1, keepdim=True)
            mean_norm = row_norms.mean()
            self.row_norm_stats = {
                "mean_norm": float(mean_norm.item()),
                "std_norm": float(row_norms.std().item()),
                "min_norm": float(row_norms.min().item()),
                "max_norm": float(row_norms.max().item()),
            }
            w_ctrl = w * (mean_norm / row_norms.clamp(min=1e-12))
            # Keep w_ctrl on CPU if lm_head itself is CPU-offloaded (avoids holding 2GB fp32 in VRAM).
            ctrl_dev = torch.device("cpu") if offloaded_to_cpu else lm_dev
            self.w_ctrl = w_ctrl.to(ctrl_dev)

    @property
    def device(self) -> torch.device:
        return _module_device(self.lm.embed_tokens, torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    @property
    def head_device(self) -> torch.device:
        return _module_device(self.lm_head, self.device)

    def _build_masks(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor | None):
        if attention_mask is not None:
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids = position_ids.masked_fill(attention_mask == 0, 0).to(inputs_embeds.device)
        else:
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)

        mask_kwargs = {
            "config": self.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "cache": None,
            "position_ids": position_ids,
        }
        causal_mask_mapping = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
            "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
        }
        relative_distance_mapping = {
            "full_attention": get_relative_distance(inputs_embeds, None, is_sliding=False),
            "sliding_attention": get_relative_distance(inputs_embeds, None, is_sliding=True),
        }
        return position_ids, causal_mask_mapping, relative_distance_mapping

    def _readout_last_token_normed(
        self,
        block_states: torch.Tensor,
        hidden_states: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Mix active + completed blocks via lm.final_input, norm, and slice last token -> (B, D)."""
        fi_dev = _module_device(self.lm.final_input, hidden_states.device)
        mixed = self.lm.final_input(block_states.to(fi_dev), hidden_states.to(fi_dev))[0]
        norm_dev = _module_device(self.lm.norm, fi_dev)
        normed = self.lm.norm(mixed[:, -1, :].to(norm_dev)).to(out_dtype)
        return normed.to(self.head_device)

    @torch.inference_mode()
    def run_coda(
        self,
        hidden_states: torch.Tensor,
        block_states: torch.Tensor,
        position_ids: torch.Tensor,
        causal_mask_mapping: dict[str, torch.Tensor],
        relative_distance_mapping: dict[str, torch.Tensor],
        out_dtype: torch.dtype,
        record_visits: bool = True,
    ) -> tuple[torch.Tensor, list[tuple[str, torch.Tensor]]]:
        """Run coda layers (19..24) from end-of-pass state; return (B, D) final state and visits."""
        coda_h = hidden_states
        coda_b = block_states
        coda_visits: list[tuple[str, torch.Tensor]] = []

        for rel_idx, decoder_layer in enumerate(self.lm.layers[self.loop_end :]):
            layer_1idx = self.loop_end + rel_idx + 1
            ldev = _module_device(decoder_layer, coda_h.device)
            new_h = decoder_layer(
                coda_h.to(ldev),
                coda_b.to(ldev),
                attention_mask=causal_mask_mapping[decoder_layer.attention_type].to(ldev),
                relative_distance=relative_distance_mapping[decoder_layer.attention_type].to(ldev),
                conv_mask=causal_mask_mapping["linear_attention"].to(ldev),
                cache=None,
                position_ids=position_ids.to(ldev),
            )
            if decoder_layer.is_block_boundary:
                coda_b = torch.cat([coda_b.to(coda_h.device), coda_h.unsqueeze(-2)], dim=-2)
            coda_h = new_h
            if record_visits:
                normed = self._readout_last_token_normed(coda_b, coda_h, out_dtype)
                coda_visits.append((f"coda_L{layer_1idx}", normed))

        final_normed = coda_visits[-1][1] if record_visits else self._readout_last_token_normed(coda_b, coda_h, out_dtype)
        return final_normed, coda_visits

    @torch.inference_mode()
    def forward_with_traces(
        self,
        input_ids: torch.Tensor,
        num_passes: int | None = None,
        attention_mask: torch.Tensor | None = None,
        record_coda_all_passes: bool = True,
    ) -> LoopedForwardOutputs:
        """Run forward pass up to `num_passes`, returning exact per-P traces for all p=1..num_passes."""
        if num_passes is None:
            num_passes = int(self.config.loop_num_passes)

        inputs_embeds = self.lm.embed_tokens(input_ids.to(self.device))
        out_dtype = inputs_embeds.dtype
        position_ids, causal_mask_mapping, relative_distance_mapping = self._build_masks(
            inputs_embeds, attention_mask
        )

        hidden_states = inputs_embeds
        block_states = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])

        prefix_labels: list[str] = []
        prefix_normed: list[torch.Tensor] = []  # each (B, D)
        coda_pass_labels: list[str] = []
        coda_normed_list: list[torch.Tensor] = []  # each (B, D)
        visit_labels_by_pass: dict[int, list[str]] = {}
        visit_hidden_by_pass: dict[int, torch.Tensor] = {}

        # Prelude (layers 1..6 -> indices 0..5)
        for idx, decoder_layer in enumerate(self.lm.layers[: self.loop_start]):
            ldev = _module_device(decoder_layer, hidden_states.device)
            new_h = decoder_layer(
                hidden_states.to(ldev),
                block_states.to(ldev),
                attention_mask=causal_mask_mapping[decoder_layer.attention_type].to(ldev),
                relative_distance=relative_distance_mapping[decoder_layer.attention_type].to(ldev),
                conv_mask=causal_mask_mapping["linear_attention"].to(ldev),
                cache=None,
                position_ids=position_ids.to(ldev),
            )
            if decoder_layer.is_block_boundary:
                block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = new_h
            prefix_labels.append(f"prelude_L{idx + 1}")
            prefix_normed.append(self._readout_last_token_normed(block_states, hidden_states, out_dtype))

        pre_loop_hidden_states, pre_loop_block_states = hidden_states, block_states
        num_pre_loop_blocks = pre_loop_block_states.shape[-2]

        def _record_pass_coda(p_num: int, h_end: torch.Tensor, b_end: torch.Tensor):
            need_coda_visits = record_coda_all_passes or (p_num == num_passes)
            coda_final, coda_visits = self.run_coda(
                h_end,
                b_end,
                position_ids,
                causal_mask_mapping,
                relative_distance_mapping,
                out_dtype,
                record_visits=need_coda_visits,
            )
            coda_pass_labels.append(f"after_pass{p_num}")
            coda_normed_list.append(coda_final)
            if need_coda_visits:
                v_labels = list(prefix_labels) + [lbl for lbl, _ in coda_visits]
                v_tensors = list(prefix_normed) + [vec for _, vec in coda_visits]
                visit_labels_by_pass[p_num] = v_labels
                visit_hidden_by_pass[p_num] = torch.stack(v_tensors, dim=1)  # (B, n_visits, D)

        # Pass 1 through Core (layers 7..18 -> indices 6..17)
        for rel_idx, decoder_layer in enumerate(self.lm.layers[self.loop_start : self.loop_end]):
            layer_1idx = self.loop_start + rel_idx + 1
            ldev = _module_device(decoder_layer, hidden_states.device)
            new_h = decoder_layer(
                hidden_states.to(ldev),
                block_states.to(ldev),
                attention_mask=causal_mask_mapping[decoder_layer.attention_type].to(ldev),
                relative_distance=relative_distance_mapping[decoder_layer.attention_type].to(ldev),
                conv_mask=causal_mask_mapping["linear_attention"].to(ldev),
                cache=None,
                position_ids=position_ids.to(ldev),
            )
            if decoder_layer.is_block_boundary:
                block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = new_h
            prefix_labels.append(f"pass1_L{layer_1idx}")
            prefix_normed.append(self._readout_last_token_normed(block_states, hidden_states, out_dtype))

        _record_pass_coda(1, hidden_states, block_states)

        # Passes 2..num_passes through Core
        msg_dev = _module_device(self.lm.message_input, hidden_states.device)
        for loop_idx in range(1, num_passes):
            previous_block_states = block_states[..., num_pre_loop_blocks + 1 :, :].to(msg_dev)
            previous_hidden_states = hidden_states.to(msg_dev)
            hidden_states, block_states = pre_loop_hidden_states, pre_loop_block_states

            for loop_layer_idx, decoder_layer in enumerate(self.lm.layers[self.loop_start : self.loop_end]):
                layer_1idx = self.loop_start + loop_layer_idx + 1
                messages = self.lm.message_input(previous_block_states, previous_hidden_states, loop_layer_idx)
                ldev = _module_device(decoder_layer, hidden_states.device)
                new_h = decoder_layer(
                    hidden_states.to(ldev),
                    block_states.to(ldev),
                    messages.to(ldev),
                    attention_mask=causal_mask_mapping[decoder_layer.attention_type].to(ldev),
                    relative_distance=relative_distance_mapping[decoder_layer.attention_type].to(ldev),
                    conv_mask=causal_mask_mapping["linear_attention"].to(ldev),
                    cache=None,
                    position_ids=position_ids.to(ldev),
                )
                if decoder_layer.is_block_boundary:
                    block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
                hidden_states = new_h
                prefix_labels.append(f"pass{loop_idx + 1}_L{layer_1idx}")
                prefix_normed.append(self._readout_last_token_normed(block_states, hidden_states, out_dtype))

            _record_pass_coda(loop_idx + 1, hidden_states, block_states)

        final_logits = self.compute_logits(coda_normed_list[-1], control=False)
        return LoopedForwardOutputs(
            final_logits=final_logits,
            visit_labels_by_pass=visit_labels_by_pass,
            visit_hidden_by_pass=visit_hidden_by_pass,
            coda_pass_labels=coda_pass_labels,
            coda_hidden_normed=torch.stack(coda_normed_list, dim=1),  # (B, num_passes, D)
        )

    @torch.inference_mode()
    def compute_logits(self, normed_states: torch.Tensor, control: bool = False) -> torch.Tensor:
        """Project normed hidden states (..., D) to softcapped vocab logits (..., V) in float32."""
        head_dev = self.head_device
        normed_states = normed_states.to(head_dev)
        if not control:
            logits = self.lm_head(normed_states).float()
        else:
            x_f = normed_states.float()
            if self.w_ctrl.device == head_dev:
                logits = F.linear(x_f, self.w_ctrl)
            else:
                chunks = [F.linear(x_f, w_chunk.to(head_dev)) for w_chunk in self.w_ctrl.split(50_000, dim=0)]
                logits = torch.cat(chunks, dim=-1)
        return self.logit_softcap(logits)

    @torch.inference_mode()
    def verify_against_native(
        self,
        input_ids: torch.Tensor,
        num_passes: int = 3,
    ) -> float:
        """Verify wrapper reproduces model's own logits at P=num_passes; return max abs diff."""
        prev_p = self.config.loop_num_passes
        self.config.loop_num_passes = num_passes
        try:
            native_out = self.model(input_ids=input_ids.to(self.device), use_cache=False, logits_to_keep=1)
            native_logits = native_out.logits[:, -1, :].float().to(self.head_device)
        finally:
            self.config.loop_num_passes = prev_p

        trace_out = self.forward_with_traces(
            input_ids=input_ids,
            num_passes=num_passes,
            record_coda_all_passes=False,
        )
        max_abs_diff = float((trace_out.final_logits - native_logits).abs().max().item())
        return max_abs_diff
