# looped-latent-language-es

Investigating whether Thinking Machines' variable-loop transformer (`thinkingmachines/TML-d24-varloop-research`) decodes intermediate representations via English when translating from Spanish (`es → fr` and `es → ca`), and how latent language trajectories, coda-lens transitions, and translation accuracy evolve across loop pass counts `P ∈ {1, 2, 3, 4, 5}`.

Inspired by Wendler et al. (2024), *"Do Llamas Work in English? On the Latent Language of Multilingual Transformers"*, and Goodfire / NNsight's interpretability work on Inkling 2 Mini (*"Interpreting Inkling 2 Mini"*, *"Opening the box of Inkling 2 Mini"*).

## Repository Structure

- `data/words.csv`: 150 concrete nouns in Spanish (`es`), Catalan (`ca`), French (`fr`), English (`en`), and Chinese (`zh`), copied from [DavidFlorez/latent-language-es](https://github.com/DavidFlorez/latent-language-es).
- `prompts.py`: Raw-text Wendler-style 5-shot translation prompt builder with zero English text.
- `model_wrapper.py`: Custom wrapper exposing every prelude (`1–6`), looped core (`7–18` × `P` passes), and coda (`19–24`) hidden state, cross-pass message bank, and coda-lens readout after any pass `p ≤ P`, verified against native model logits at `P = 3`.
- `eval_looped.py`: Tokenizer single-token audit, per-pass coda-lens, unrolled logit-lens, row-norm rescaled `lm_head` control, and summary metric computation.
- `plotting.py`: Per-`P` unrolled depth plots (mean ± 95% bootstrap CI), coda-lens-by-pass plots, accuracy vs. `P`, and top-5 decoded token tables.
- `run.py`: Single CLI entry point (`python run.py --passes 1-5 --direction es-fr`).
- `figures/`: Generated visualizations.
- `results/`: `summary.csv`, tokenizer statistics, per-word arrays, and top-5 decoded token tables.
- `NOTES.md`: Dated experiment log, setup details, results, and limitations.

## Setup (Google Colab)

Designed for Google Colab G4 (`RTX PRO 6000 Blackwell`, 96GB) in native mixed precision, with automatic CPU+GPU `bfloat16` dequantized fallback when `--allow-non-blackwell` is passed (tested on Colab `T4 High-RAM` with `transformers==5.24.1`).

```bash
pip install -r requirements.txt
```

## Usage

```bash
python run.py --passes 1-5 --direction es-fr
python run.py --passes 1-5 --direction es-fr,es-ca
python run.py --model thinkingmachines/Inkling-2-Mini --passes 3 --direction es-fr,es-ca
```

Pass `--allow-non-blackwell` to run on `< 32 GB` / non-Blackwell GPUs (e.g. Colab T4 High-RAM with `batch_size=8`).

## Key Findings

- **Latent English surge at Coda entry (`coda_L19`–`L21`)**: On `thinkingmachines/TML-d24-varloop-research` (`P=1..5`), prelude and looped-core logit-lens decoding stays near `0%` (`<= 1.9%`), then spikes sharply to **`67.1%–67.8%` English (`es-fr`)** and **`64.1%–64.9%` English (`es-ca`)** at **`coda_L19`** before translating to `91%–94%` French/Catalan in `L22–L24` (`96.0%–96.7%` final accuracy). The row-norm rescaled `lm_head` control matches standard curves within `<= 0.0004`.
- **Varloop (`P=1..5`) vs. fixed-`P=3` (`Inkling-2-Mini`)**: `TML-d24-varloop-research` already solves coda-lens after Pass 1 (`93.3%` fr / `91.0%` ca), whereas `Inkling-2-Mini` refines progressively across passes (`57.4% -> 62.9% -> 93.7%` on `es-fr`; `42.0% -> 52.7% -> 90.9%` on `es-ca`) and peaks at `70.4%` (`es-fr`) / `60.4%` (`es-ca`) English at `coda_L19`. See [NOTES.md](NOTES.md) and [results/summary.csv](results/summary.csv).
