# vapd
Verifier-Aware Parallel Decoding: Training-Free Acceleration for Autoregressive Language Models

## Phase 1 (HF greedy + prompt n-gram + VAPD sequence)

From the repo root:

```bash
pip install -r requirements.txt
# fast unit tests (no downloads)
pytest vapd_phase1/tests -m "not integration"
# optional: tiny HF model exactness checks
pytest vapd_phase1/tests -m integration
```

Run evaluation (downloads model + datasets):

```bash
python -m vapd_phase1.run_eval --config vapd_phase1/configs/qwen_1_5b.yaml
python -m vapd_phase1.analyze_results --results-dir vapd_phase1/results
```

Smoke mode (small GPT-2; needs HuggingFace dataset cache space):

```bash
python -m vapd_phase1.run_eval \
  --config vapd_phase1/configs/gpt2_smoke.yaml \
  --max-samples 2 \
  --datasets gsm8k \
  --methods greedy prompt_k2 vapd
```

Full Phase 1 matrix (downloads Qwen + datasets; GPU recommended):

```bash
python -m vapd_phase1.run_eval --config vapd_phase1/configs/qwen_1_5b.yaml
```

If the default Hugging Face cache disk is full (`OSError: [Errno 28] No space left on device`), use a directory **you control** on a disk with free space (create it first if needed):

```bash
mkdir -p "$HOME/.cache/huggingface/vapd-datasets"
export HF_DATASETS_CACHE="$HOME/.cache/huggingface/vapd-datasets"
python -m vapd_phase1.run_eval --config vapd_phase1/configs/qwen_1_5b.yaml
# or pass explicitly (same idea: real path, not a doc placeholder)
python -m vapd_phase1.run_eval \
  --config vapd_phase1/configs/qwen_1_5b.yaml \
  --datasets-cache-dir "$HOME/.cache/huggingface/vapd-datasets"
```

CNN/DailyMail is loaded with **streaming** and only the first *N* rows are read, so it no longer fills the cache with the full split. Newer `datasets` versions also reject `trust_remote_code` on this dataset; that flag has been removed.
