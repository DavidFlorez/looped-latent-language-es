"""Evaluation pipeline for looped-latent-language-es: tokenizer audit, coda-lens, logit-lens, and control."""

from __future__ import annotations

import os
import time
import unicodedata
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from model_wrapper import LoopedInklingWrapper
from prompts import ALL_LANGS, build_few_shot_prompt, normalize_direction, parse_direction


def get_hf_token() -> str | None:
    """Resolve optional HF_TOKEN from environment or local HF token cache."""
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_HUB_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    try:
        from huggingface_hub import get_token

        val = get_token()
        if isinstance(val, str) and val.strip():
            return val.strip()
    except Exception:
        pass
    return None


def build_piece_to_token_ids(tokenizer, max_vocab_size: int | None = None) -> dict[str, list[int]]:
    """Decode every non-special vocabulary token preserving leading whitespace."""
    vocab = tokenizer.get_vocab()
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])

    valid_ids = [
        int(tid)
        for tid in vocab.values()
        if tid not in special_ids and (max_vocab_size is None or int(tid) < max_vocab_size)
    ]
    valid_ids.sort()

    anchor_ids = tokenizer.encode("Hello", add_special_tokens=False)
    anchor_text = tokenizer.decode(anchor_ids, clean_up_tokenization_spaces=False)

    piece_to_ids: dict[str, list[int]] = {}
    chunk_size = 8192
    for start in range(0, len(valid_ids), chunk_size):
        chunk = valid_ids[start : start + chunk_size]
        seqs = [anchor_ids + [tid] for tid in chunk]
        decoded_list = tokenizer.batch_decode(
            seqs, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        for tid, decoded in zip(chunk, decoded_list):
            if not decoded.startswith(anchor_text):
                continue
            piece = decoded[len(anchor_text) :]
            if not piece or not piece.strip() or "\ufffd" in piece:
                continue
            piece_nfc = unicodedata.normalize("NFC", piece)
            piece_to_ids.setdefault(piece_nfc, []).append(tid)

    return piece_to_ids


def get_prefix_token_ids(word: str, piece_to_ids: dict[str, list[int]]) -> list[int]:
    """Return all vocab token IDs that can start `word` (with and without a leading space)."""
    w = unicodedata.normalize("NFC", word.strip())
    if not w:
        return []

    found_ids: set[int] = set()
    for i in range(1, len(w) + 1):
        prefix = w[:i]
        for candidate in (prefix, " " + prefix):
            if candidate in piece_to_ids:
                found_ids.update(piece_to_ids[candidate])
    return sorted(found_ids)


def format_token_piece(
    tid: int,
    tokenizer,
    id_to_piece: dict[int, str],
    anchor_ids: list[int],
    anchor_text: str,
    special_ids: set[int],
) -> str:
    """Decode a single token ID preserving leading space."""
    if tid in id_to_piece:
        return id_to_piece[tid]
    if tid in special_ids:
        return tokenizer.decode([tid], skip_special_tokens=False)
    decoded = tokenizer.decode(anchor_ids + [tid], clean_up_tokenization_spaces=False)
    if decoded.startswith(anchor_text):
        return decoded[len(anchor_text) :]
    return tokenizer.decode([tid], clean_up_tokenization_spaces=False)


def compute_tokenizer_stats(df: pd.DataFrame, tokenizer, model_id: str) -> pd.DataFrame:
    """Count single-token words per language (no space, with space, either)."""
    vocab_size = len(tokenizer)
    records = []
    for lang in ALL_LANGS:
        words = df[lang].tolist()
        lens_no = [len(tokenizer.encode(w, add_special_tokens=False)) for w in words]
        lens_sp = [len(tokenizer.encode(" " + w, add_special_tokens=False)) for w in words]
        s_no = sum(1 for n in lens_no if n == 1)
        s_sp = sum(1 for n in lens_sp if n == 1)
        s_either = sum(1 for a, b in zip(lens_no, lens_sp) if a == 1 or b == 1)
        records.append(
            {
                "model": model_id,
                "vocab_size": vocab_size,
                "lang": lang,
                "total_words": len(words),
                "single_token_no_space": s_no,
                "single_token_with_space": s_sp,
                "single_token_either": s_either,
                "pct_single_either": round(100.0 * s_either / len(words), 1),
                "mean_tokens_no_space": round(float(np.mean(lens_no)), 2),
                "mean_tokens_with_space": round(float(np.mean(lens_sp)), 2),
            }
        )
    return pd.DataFrame(records)


@dataclass
class PassEvalResult:
    """Results for one (model, direction, P) run."""

    model_id: str
    direction: str
    num_passes: int
    src_lang: str
    tgt_lang: str
    visit_labels: list[str]
    coda_pass_labels: list[str]
    # Arrays of shape (n_words, n_steps, 3) for keys ['tgt', 'en', 'es']
    logit_probs_std: np.ndarray
    logit_probs_ctrl: np.ndarray
    coda_probs_std: np.ndarray
    coda_probs_ctrl: np.ndarray
    final_accuracy: float
    final_accuracy_ctrl: float
    top5_records: list[dict[str, Any]]
    elapsed_sec: float = 0.0


@torch.inference_mode()
def evaluate_passes_batched(
    wrapper: LoopedInklingWrapper,
    tokenizer,
    model_id: str,
    df: pd.DataFrame,
    direction: str,
    passes_list: list[int],
    piece_to_ids: dict[str, list[int]],
    batch_size: int = 15,
    num_shots: int = 5,
    seed: int = 42,
    example_words: tuple[str, ...] = ("perro", "manzana", "libro"),
) -> dict[int, PassEvalResult]:
    """Evaluate all P in `passes_list` simultaneously from batched `max(passes_list)` runs."""
    norm_dir = normalize_direction(direction)
    src_lang, tgt_lang = parse_direction(norm_dir)
    max_p = max(passes_list)
    n_words = len(df)
    head_dev = wrapper.head_device

    prompts = [build_few_shot_prompt(df, idx, norm_dir, num_shots=num_shots, seed=seed) for idx in range(n_words)]

    # Preallocate per-P containers
    logit_std_map: dict[int, np.ndarray] = {}
    logit_ctrl_map: dict[int, np.ndarray] = {}
    coda_std_map: dict[int, np.ndarray] = {}
    coda_ctrl_map: dict[int, np.ndarray] = {}
    hits_std = {p: 0 for p in passes_list}
    hits_ctrl = {p: 0 for p in passes_list}
    top5_map: dict[int, list[dict[str, Any]]] = {p: [] for p in passes_list}
    visit_labels_map: dict[int, list[str]] = {}
    coda_labels_map: dict[int, list[str]] = {p: [f"after_pass{k}" for k in range(1, p + 1)] for p in passes_list}

    for p in passes_list:
        n_visits = 6 + 12 * p + 6
        logit_std_map[p] = np.zeros((n_words, n_visits, 3), dtype=np.float32)
        logit_ctrl_map[p] = np.zeros((n_words, n_visits, 3), dtype=np.float32)
        coda_std_map[p] = np.zeros((n_words, p, 3), dtype=np.float32)
        coda_ctrl_map[p] = np.zeros((n_words, p, 3), dtype=np.float32)

    # Precompute prefix token IDs per word
    word_tids: list[dict[str, list[int]]] = []
    for idx in range(n_words):
        row = df.iloc[idx]
        word_tids.append(
            {
                "tgt": get_prefix_token_ids(row[tgt_lang], piece_to_ids),
                "en": get_prefix_token_ids(row["en"], piece_to_ids),
                "es": get_prefix_token_ids(row[src_lang], piece_to_ids),
            }
        )

    id_to_piece = {tid: piece for piece, tids in piece_to_ids.items() for tid in tids}
    anchor_ids = tokenizer.encode("Hello", add_special_tokens=False)
    anchor_text = tokenizer.decode(anchor_ids, clean_up_tokenization_spaces=False)
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    example_set = set(example_words)

    # Sort indices by prompt length to minimize left-padding overhead
    order = sorted(range(n_words), key=lambda i: len(prompts[i]))
    t_start = time.time()

    for b0 in tqdm(range(0, n_words, batch_size), desc=f"{model_id.split('/')[-1]} [{norm_dir}] P=1..{max_p}"):
        batch_indices = order[b0 : b0 + batch_size]
        batch_prompts = [prompts[i] for i in batch_indices]

        if len(batch_prompts) == 1:
            enc = tokenizer(batch_prompts[0], return_tensors="pt", add_special_tokens=True)
            attn_mask = None
        else:
            enc = tokenizer(batch_prompts, return_tensors="pt", padding=True, add_special_tokens=True)
            attn_mask = enc["attention_mask"]

        traces = wrapper.forward_with_traces(
            input_ids=enc["input_ids"],
            num_passes=max_p,
            attention_mask=attn_mask,
            record_coda_all_passes=True,
        )

        # Compute coda probs once for all passes 1..max_p: shape (B, max_p, V)
        coda_logits_std = wrapper.compute_logits(traces.coda_hidden_normed, control=False)
        coda_logits_ctrl = wrapper.compute_logits(traces.coda_hidden_normed, control=True)
        coda_p_std_all = torch.softmax(coda_logits_std, dim=-1)
        coda_p_ctrl_all = torch.softmax(coda_logits_ctrl, dim=-1)

        # Unique visits: prelude (6) + core passes (12 * max_p) + coda_1..max_p (6 * max_p)
        # Project unique visit hidden states once per P (coda_L19..L24 differ per P, prefix is shared)
        prefix_len = 6 + 12 * max_p
        prefix_normed = traces.visit_hidden_by_pass[max_p][:, :prefix_len, :]  # (B, prefix_len, D)
        prefix_p_std = torch.softmax(wrapper.compute_logits(prefix_normed, control=False), dim=-1)
        prefix_p_ctrl = torch.softmax(wrapper.compute_logits(prefix_normed, control=True), dim=-1)

        for p in passes_list:
            if p not in visit_labels_map:
                visit_labels_map[p] = traces.visit_labels_by_pass[p]

            p_prefix_len = 6 + 12 * p
            coda_visits_normed = traces.visit_hidden_by_pass[p][:, p_prefix_len:, :]  # (B, 6, D)
            coda_v_std = torch.softmax(wrapper.compute_logits(coda_visits_normed, control=False), dim=-1)
            coda_v_ctrl = torch.softmax(wrapper.compute_logits(coda_visits_normed, control=True), dim=-1)

            visit_p_std = torch.cat([prefix_p_std[:, :p_prefix_len, :], coda_v_std], dim=1)  # (B, 6+12p+6, V)
            visit_p_ctrl = torch.cat([prefix_p_ctrl[:, :p_prefix_len, :], coda_v_ctrl], dim=1)

            for local_b, orig_idx in enumerate(batch_indices):
                tids_map = word_tids[orig_idx]
                for k_i, k_name in enumerate(("tgt", "en", "es")):
                    tids = tids_map[k_name]
                    if tids:
                        t_idx = torch.tensor(tids, dtype=torch.long, device=head_dev)
                        logit_std_map[p][orig_idx, :, k_i] = visit_p_std[local_b, :, t_idx].sum(dim=-1).cpu().numpy()
                        logit_ctrl_map[p][orig_idx, :, k_i] = visit_p_ctrl[local_b, :, t_idx].sum(dim=-1).cpu().numpy()
                        coda_std_map[p][orig_idx, :, k_i] = coda_p_std_all[local_b, :p, t_idx].sum(dim=-1).cpu().numpy()
                        coda_ctrl_map[p][orig_idx, :, k_i] = coda_p_ctrl_all[local_b, :p, t_idx].sum(dim=-1).cpu().numpy()

                tgt_set = set(tids_map["tgt"])
                top1_std = int(coda_logits_std[local_b, p - 1].argmax().item())
                top1_ctrl = int(coda_logits_ctrl[local_b, p - 1].argmax().item())
                if top1_std in tgt_set:
                    hits_std[p] += 1
                if top1_ctrl in tgt_set:
                    hits_ctrl[p] += 1

                row = df.iloc[orig_idx]
                if row["es"] in example_set:
                    for pass_i in range(p):
                        vals, ids = torch.topk(coda_p_std_all[local_b, pass_i], k=5)
                        top5 = [
                            (
                                repr(format_token_piece(int(tid), tokenizer, id_to_piece, anchor_ids, anchor_text, special_ids)),
                                float(val),
                            )
                            for val, tid in zip(vals.cpu().tolist(), ids.cpu().tolist())
                        ]
                        top5_map[p].append(
                            {
                                "model": model_id,
                                "direction": norm_dir,
                                "P": p,
                                "es_word": row["es"],
                                "tgt_word": row[tgt_lang],
                                "en_word": row["en"],
                                "stage": f"P{p}_after_pass{pass_i + 1}",
                                "top5": top5,
                            }
                        )

        del enc, traces, coda_logits_std, coda_logits_ctrl, coda_p_std_all, coda_p_ctrl_all
        del prefix_p_std, prefix_p_ctrl
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    total_elapsed = time.time() - t_start
    results: dict[int, PassEvalResult] = {}
    for p in passes_list:
        results[p] = PassEvalResult(
            model_id=model_id,
            direction=norm_dir,
            num_passes=p,
            src_lang=src_lang,
            tgt_lang=tgt_lang,
            visit_labels=visit_labels_map[p],
            coda_pass_labels=coda_labels_map[p],
            logit_probs_std=logit_std_map[p],
            logit_probs_ctrl=logit_ctrl_map[p],
            coda_probs_std=coda_std_map[p],
            coda_probs_ctrl=coda_ctrl_map[p],
            final_accuracy=hits_std[p] / n_words,
            final_accuracy_ctrl=hits_ctrl[p] / n_words,
            top5_records=top5_map[p],
            elapsed_sec=total_elapsed,
        )
    return results


def summarize_result(res: PassEvalResult, elapsed_sec: float | None = None) -> list[dict[str, Any]]:
    """Produce summary rows (standard and control) for summary.csv."""
    sec = res.elapsed_sec if elapsed_sec is None else elapsed_sec
    rows = []
    for lens_variant, lp, cp, acc in [
        ("standard", res.logit_probs_std, res.coda_probs_std, res.final_accuracy),
        ("norm_control", res.logit_probs_ctrl, res.coda_probs_ctrl, res.final_accuracy_ctrl),
    ]:
        mean_lp = lp.mean(axis=0)  # (n_visits, 3) -> [tgt, en, es]
        mean_cp = cp.mean(axis=0)  # (P, 3)

        peak_en_idx = int(np.argmax(mean_lp[:, 1]))
        peak_en_prob = float(mean_lp[peak_en_idx, 1])
        peak_en_where = f"visit_{peak_en_idx + 1} ({res.visit_labels[peak_en_idx]})"

        peak_coda_en_idx = int(np.argmax(mean_cp[:, 1]))
        peak_coda_en_prob = float(mean_cp[peak_coda_en_idx, 1])

        first_tgt_gt_en_pass = None
        for p_idx in range(res.num_passes):
            if mean_cp[p_idx, 0] > mean_cp[p_idx, 1]:
                first_tgt_gt_en_pass = p_idx + 1
                break

        rows.append(
            {
                "model": res.model_id.split("/")[-1],
                "direction": res.direction,
                "P": res.num_passes,
                "lens_variant": lens_variant,
                "final_accuracy": round(acc, 4),
                "peak_en_logit_prob": round(peak_en_prob, 4),
                "peak_en_logit_where": peak_en_where,
                "peak_en_coda_prob": round(peak_coda_en_prob, 4),
                "peak_en_coda_pass": peak_coda_en_idx + 1,
                "first_pass_tgt_gt_en_coda": first_tgt_gt_en_pass if first_tgt_gt_en_pass is not None else "never",
                "final_tgt_prob": round(float(mean_cp[-1, 0]), 4),
                "final_en_prob": round(float(mean_cp[-1, 1]), 4),
                "final_es_prob": round(float(mean_cp[-1, 2]), 4),
                "elapsed_sec_total_batch": round(sec, 1),
            }
        )
    return rows
