# Experiment Notes: `looped-latent-language-es`

## Goal
Test whether Thinking Machines' variable-loop transformer (`thinkingmachines/TML-d24-varloop-research`) decodes intermediate representations via English when translating from Spanish (`es -> fr` and `es -> ca`) using Wendler-style raw-text few-shot prompts with zero English anywhere, and measure how latent English / target / Spanish probability trajectories and final accuracy change with the number of loop passes `P in 1..5`.

## Setup
- **Primary model**: `thinkingmachines/TML-d24-varloop-research` (24 physical layers: Prelude layers 1–6 [`0..5`], Looped Core layers 7–18 [`6..17`] repeated `P` times, Coda layers 19–24 [`18..23`]).
- **Comparison model**: `thinkingmachines/Inkling-2-Mini` (fixed `P=3`, identical `inkling2_loop` architecture).
- **Software**: `transformers==5.24.1`, `torch==2.14.1+cu130`, `accelerate`, `numpy`, `pandas`, `matplotlib`, `tqdm`.
- **Runtime**: Google Colab `T4` High-RAM VM (`Tesla T4`, `14.56 GB` VRAM, `sm_75`, `50.99 GB` CPU RAM, `1.87 CU/hr`), used after explicit user override of the Blackwell `>= 32 GB` guard (`--allow-non-blackwell`) because `colab-cli` G4 assignment continued returning HTTP 503 (`googlecolab/google-colab-cli#273`). Weights were dequantized from checkpoint NVFP4/MXFP8 to `bfloat16` on load via `Inkling2LoopDequantizeExperts` with `device_map="auto"` CPU+GPU offload (`embed_tokens` + `layers.0..3` on `cuda:0`, remaining layers + `lm_head` in CPU RAM; `w_ctrl` streamed from CPU in `50,000`-row vocab chunks).
- **Exact commands executed on Colab**:
  ```bash
  python3 -u run.py --passes 1-5 --direction es-fr,es-ca --batch-size 8 --allow-non-blackwell
  python3 -u run.py --model thinkingmachines/Inkling-2-Mini --passes 3 --direction es-fr,es-ca --batch-size 8 --allow-non-blackwell
  ```

## Dated Log (Attempts, Errors & Fixes)
- **2026-11-23**:
  - Reviewed HF model card (`thinkingmachines/TML-d24-varloop-research`), `config.json`, Thinking Machines release post (`inkling-2-mini`), Goodfire's *"Interpreting Inkling 2 Mini"* & appendix (attention residuals over 6-layer blocks, cross-pass message bank + rank-64 keep/gain gates, logit-lens vs coda-lens), and NNsight's *"Opening the box of Inkling 2 Mini using NNsight+NDIF"* (`llm.final_input`, `llm.message_input`, `loop_num_passes`), plus `transformers` `modeling_inkling2_loop.py`.
  - Initialized repo `looped-latent-language-es`, copied `data/words.csv` (150 nouns across `es, ca, fr, en, zh`) from `DavidFlorez/latent-language-es`, implemented `prompts.py`, `gpu_guard.py`, `model_wrapper.py`, `eval_looped.py`, `plotting.py`, `run.py`, `requirements.txt`, `README.md`.
  - Created GitHub repo `https://github.com/DavidFlorez/looped-latent-language-es` and pushed initial milestones (`3bbec8d`, `493b309`, `6fb0874`).
  - Attempted to provision Colab G4 runtime (`colab new -s inkling-g4 --gpu G4`) across 4 attempts (`11:29`–`11:43` PST); `GET /tun/m/assign` returned `200 OK` while `POST /tun/m/assign` timed out with HTTP `503 Service Unavailable` (`googlecolab/google-colab-cli#273`). Retried at `13:51–13:52 PST` with the same `503`.
- **2026-11-30**:
  - **09:02–09:03 PST**: Retried `colab new -s inkling-g4 --gpu G4`; `POST /tun/m/assign` still returned HTTP `503`.
  - **09:30–09:47 PST**: User connected a browser-allocated `T4 High-RAM` VM (`Tesla T4`, `14.56 GB` VRAM, `50.99 GB` CPU RAM) and overrode the Blackwell guard (`--allow-non-blackwell`). Added comma-separated/`all` direction support to `run.py` (`f48d067`) so `es-fr` and `es-ca` share a single model load.
  - **09:51–11:39 PST**: Debugged two T4 CPU-offload edge cases in `model_wrapper.py`:
    1. Under `accelerate` CPU offload, `lm_head.weight` is replaced by a `meta` placeholder while the tensor lives in `lm_head._hf_hook.weights_map['weight']`. Fixed `LoopedInklingWrapper.__init__` to extract `weights_map['weight']` and keep `w_ctrl` in CPU RAM, streaming 50k vocab chunks in `compute_logits` (`89d68f2`).
    2. `create_recurrent_attention_mask` returns `None` for `conv_mask` when `attention_mask=None`. Added `_call_layer` with `None`-safe device moves (`adb41c2`).
  - **11:41–12:26 PST (`TML-d24-varloop-research`, `P=1..5`, `batch_size=8`, 150 words)**:
    - Model load: `207.1s`. Wrapper vs. native logits `max_abs_diff = 0.00000000e+00` verified at **all five pass counts `P=1, 2, 3, 4, 5`**.
    - Compute time: `es-fr` finished 19 batches in `1103.8s` (`58.09s/batch`); `es-ca` finished 19 batches in `1099.5s` (`57.86s/batch`).
  - **12:27–12:54 PST (`thinkingmachines/Inkling-2-Mini`, `P=3`, `batch_size=8`, 150 words)**:
    - Model load: `261.5s`. Wrapper vs. native logits `max_abs_diff = 0.00000000e+00` at `P=3`.
    - Compute time: `es-fr` finished in `625.7s` (`32.93s/batch`); `es-ca` finished in `631.7s` (`33.24s/batch`).
    - Downloaded all `results/` and `figures/`, stopped `t4hm` (`Usage rate: 0.00/hr`, `Active assignments: 0`, remaining balance `436.46` CU).

## Tokenizer Single-Token Audit (`vocab_size = 200,058`, N = 150 nouns)
Identical tokenizer across `TML-d24-varloop-research` and `Inkling-2-Mini` (`results/tokenizer_stats_*.csv`):
| Language | Single-token (no space) | Single-token (with space) | Single-token (either) | Mean tokens (no space / with space) |
| :--- | ---: | ---: | ---: | ---: |
| `es` | 71 (47.3%) | 53 (35.3%) | **75 (50.0%)** | 1.59 / 1.75 |
| `ca` | 58 (38.7%) | 36 (24.0%) | **59 (39.3%)** | 1.77 / 2.00 |
| `fr` | 93 (62.0%) | 69 (46.0%) | **93 (62.0%)** | 1.45 / 1.65 |
| `en` | 138 (92.0%) | 110 (73.3%) | **138 (92.0%)** | 1.09 / 1.29 |
| `zh` | 58 (38.7%) | 0 (0.0%) | **58 (38.7%)** | 1.63 / 2.63 |

## Key Results (`results/summary.csv`)
| Model | Direction | P | Lens | Final Acc | Peak EN (Logit Lens) | Peak Location | Peak EN (Coda Lens) | First Pass Tgt > EN (Coda) | Final Tgt / EN / ES |
| :--- | :--- | ---: | :--- | ---: | ---: | :--- | ---: | ---: | :--- |
| `TML-d24-varloop-research` | `es-fr` | 1 | `standard` | 0.9600 | **0.6772** | `visit_19 (coda_L19)` | 0.0007 | 1 | 0.9327 / 0.0007 / 0.1101 |
| `TML-d24-varloop-research` | `es-fr` | 1 | `norm_control` | 0.9600 | 0.6770 | `visit_19 (coda_L19)` | 0.0007 | 1 | 0.9326 / 0.0007 / 0.1102 |
| `TML-d24-varloop-research` | `es-fr` | 2 | `standard` | 0.9667 | **0.6711** | `visit_31 (coda_L19)` | 0.0007 | 1 | 0.9386 / 0.0003 / 0.1098 |
| `TML-d24-varloop-research` | `es-fr` | 3 | `standard` | 0.9600 | **0.6768** | `visit_43 (coda_L19)` | 0.0007 | 1 | 0.9390 / 0.0003 / 0.1101 |
| `TML-d24-varloop-research` | `es-fr` | 4 | `standard` | 0.9600 | **0.6776** | `visit_55 (coda_L19)` | 0.0007 | 1 | 0.9396 / 0.0003 / 0.1097 |
| `TML-d24-varloop-research` | `es-fr` | 5 | `standard` | 0.9600 | **0.6731** | `visit_67 (coda_L19)` | 0.0007 | 1 | 0.9384 / 0.0003 / 0.1098 |
| `TML-d24-varloop-research` | `es-ca` | 1 | `standard` | 0.9667 | **0.6465** | `visit_19 (coda_L19)` | 0.0012 | 1 | 0.9101 / 0.0012 / 0.2668 |
| `TML-d24-varloop-research` | `es-ca` | 2 | `standard` | 0.9600 | **0.6413** | `visit_31 (coda_L19)` | 0.0015 | 1 | 0.9108 / 0.0015 / 0.2562 |
| `TML-d24-varloop-research` | `es-ca` | 3 | `standard` | 0.9600 | **0.6494** | `visit_43 (coda_L19)` | 0.0015 | 1 | 0.9161 / 0.0013 / 0.2558 |
| `TML-d24-varloop-research` | `es-ca` | 4 | `standard` | 0.9600 | **0.6457** | `visit_55 (coda_L19)` | 0.0015 | 1 | 0.9215 / 0.0009 / 0.2583 |
| `TML-d24-varloop-research` | `es-ca` | 5 | `standard` | 0.9600 | **0.6451** | `visit_67 (coda_L19)` | 0.0015 | 1 | 0.9220 / 0.0010 / 0.2586 |
| `Inkling-2-Mini` | `es-fr` | 3 | `standard` | 0.9667 | **0.7038** | `visit_43 (coda_L19)` | 0.0310 | 1 | 0.9365 / 0.0005 / 0.1126 |
| `Inkling-2-Mini` | `es-fr` | 3 | `norm_control` | 0.9667 | 0.7042 | `visit_43 (coda_L19)` | 0.0311 | 1 | 0.9364 / 0.0005 / 0.1126 |
| `Inkling-2-Mini` | `es-ca` | 3 | `standard` | 0.9600 | **0.6037** | `visit_43 (coda_L19)` | 0.0114 | 1 | 0.9090 / 0.0021 / 0.2626 |
| `Inkling-2-Mini` | `es-ca` | 3 | `norm_control` | 0.9600 | 0.6040 | `visit_43 (coda_L19)` | 0.0115 | 1 | 0.9091 / 0.0021 / 0.2626 |

*(All `norm_control` rows match `standard` within `<= 0.0004` probability mass and `0.000` accuracy across every `P` and direction, ruling out `lm_head` row-norm bias.)*

### Takeaways
1. **Latent English sits at the start of the Coda (`coda_L19`–`L21`), not in the Prelude or Core**: Across every pass count `P=1..5` (`TML-d24-varloop-research`) and in `Inkling-2-Mini` (`P=3`), prelude (`L1–6`) and looped core (`L7–18`) states decode near `0%` in vocabulary space (`<= 1.9%` at `L13` in varloop; `<= 6.4%` at `pass1_L17` in `Inkling-2-Mini`). Immediately upon entering the coda at **`coda_L19`**, English surges to **64–70%**, remains elevated through `coda_L20`–`L21` (`~48–62%`), and collapses back to `< 0.3%` in `coda_L22–L24` as French/Catalan reaches `91–94%`.
2. **Sharp varloop vs. fixed-`P=3` difference in Coda-Lens**:
   - In `TML-d24-varloop-research` (trained with variable loop counts), applying the full coda (L19–24) **after Pass 1** already yields `93.3%` French / `91.0%` Catalan and `96.0%–96.7%` accuracy, flat from `P=1` through `P=5`.
   - In `Inkling-2-Mini` (trained natively at `P=3`), early-exit coda-lens actually climbs strongly across passes: `es-fr` rises from `57.4%` (`p1`) -> `62.9%` (`p2`) -> `93.7%` (`p3`), and `es-ca` rises from `42.0%` target / `42.4%` Spanish (`p1`, e.g. `"perro"` still `78.9%` `'perro'`) -> `52.7%` / `40.3%` (`p2`) -> `90.9%` / `26.3%` (`p3`, `"perro"` -> `'gos'` `99.5%`).

## Visuals
- Summary accuracy across `P`: [figures/accuracy_vs_P.png](figures/accuracy_vs_P.png)
- `TML-d24-varloop-research` (`es-fr`):
  - Unrolled logit lens `P=1..5`: [P1](figures/logit_lens_TML-d24-varloop-research_es-fr_P1.png), [P2](figures/logit_lens_TML-d24-varloop-research_es-fr_P2.png), [P3](figures/logit_lens_TML-d24-varloop-research_es-fr_P3.png), [P4](figures/logit_lens_TML-d24-varloop-research_es-fr_P4.png), [P5](figures/logit_lens_TML-d24-varloop-research_es-fr_P5.png)
  - Coda-lens by pass: [figures/coda_lens_by_pass_TML-d24-varloop-research_es-fr.png](figures/coda_lens_by_pass_TML-d24-varloop-research_es-fr.png)
  - Top-5 examples (`perro`, `manzana`, `libro`): [figures/top5_examples_TML-d24-varloop-research_es-fr.png](figures/top5_examples_TML-d24-varloop-research_es-fr.png)
- `TML-d24-varloop-research` (`es-ca`):
  - Unrolled logit lens `P=1..5`: [P1](figures/logit_lens_TML-d24-varloop-research_es-ca_P1.png), [P2](figures/logit_lens_TML-d24-varloop-research_es-ca_P2.png), [P3](figures/logit_lens_TML-d24-varloop-research_es-ca_P3.png), [P4](figures/logit_lens_TML-d24-varloop-research_es-ca_P4.png), [P5](figures/logit_lens_TML-d24-varloop-research_es-ca_P5.png)
  - Coda-lens by pass: [figures/coda_lens_by_pass_TML-d24-varloop-research_es-ca.png](figures/coda_lens_by_pass_TML-d24-varloop-research_es-ca.png)
  - Top-5 examples (`perro`, `manzana`, `libro`): [figures/top5_examples_TML-d24-varloop-research_es-ca.png](figures/top5_examples_TML-d24-varloop-research_es-ca.png)
- `Inkling-2-Mini` (`P=3`):
  - Logit lens: [es-fr](figures/logit_lens_Inkling-2-Mini_es-fr_P3.png), [es-ca](figures/logit_lens_Inkling-2-Mini_es-ca_P3.png)
  - Coda-lens by pass: [es-fr](figures/coda_lens_by_pass_Inkling-2-Mini_es-fr.png), [es-ca](figures/coda_lens_by_pass_Inkling-2-Mini_es-ca.png)
  - Top-5 examples: [es-fr](figures/top5_examples_Inkling-2-Mini_es-fr.png), [es-ca](figures/top5_examples_Inkling-2-Mini_es-ca.png)

## Surprises and Limitations
- **Precision fallback on T4**: Because Colab G4 (Blackwell) could not be allocated (`#273`) and the run executed on `T4 High-RAM` (`sm_75`), `transformers` skipped `quant_method: "modelopt"` and dequantized NVFP4/MXFP8 weights to `bfloat16` via `Inkling2LoopDequantizeExperts` (~49 GB in CPU+GPU memory). Native Blackwell NVFP4 inference remains untested on hardware, though `max_abs_diff = 0.0` confirms exact wrapper fidelity against `transformers`.
- **Logit lens mid-loop unreliability (Goodfire, 2026)**: Inkling 2 Mini / varloop resets each 6-layer block sum and uses learned softmax block attention residuals + cross-pass messages (`q/k/v/mlp_message_gate`), so `final_input + norm + lm_head` mid-loop is near-uniform noise (`<= 2%`) until entering the Coda (`coda_L19`), motivating **coda-lens**.
- **Simple single-word benchmark saturates at `P=1` in varloop**: Single concrete nouns with 5-shot prompts already reach `96%` accuracy at `P=1` in `TML-d24-varloop-research`, whereas `Inkling-2-Mini` (trained exclusively at `P=3`) shows clear multi-pass iterative refinement (`42–57%` after pass 1 -> `91–94%` after pass 3). Multi-token/complex Spanish-to-Catalan/French sentences or harder disambiguation would likely differentiate `P=1..5` in `varloop` as well.
- **Multi-token & cognate overlap**: `es` and `ca` share many identical prefixes (`libro`/`llibre` share subwords/orthographic overlap, pushing `final_es_prob ≈ 0.26` on `es-ca` vs `0.11` on `es-fr`), and `ca` has lower single-token coverage (`39.3%`) than `en` (`92.0%`).

## Next Steps
- Re-run natively in NVFP4 on a Blackwell GPU (`RTX PRO 6000 96GB` / Colab G4) once `colab-cli` G4 assignment (`#273`) is resolved to verify BF16-dequantized vs. native NVFP4 parity.
- Probe `Inkling-2-Mini` (`P=3`) vs `TML-d24-varloop-research` on harder/multi-step translation or semantic disambiguation tasks (e.g., Spanish idioms or false cognates) where `P > 1` loop passes measurably improve accuracy in `varloop` too.
