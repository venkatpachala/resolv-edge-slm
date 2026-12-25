# Export and serving

`merge_adapter.py` merges the adapter into the original BF16 base for a comparison export. `merge_dequantized.py` reconstructs the training-time NF4 base, dequantizes its linear weights, merges the adapter, and writes a BF16 export with file hashes. The latter is the source used by the recorded GGUF experiments.

```bash
python -m serving.merge_adapter
python -m serving.merge_dequantized --variant reference
python -m serving.merge_dequantized --variant standard
python -m serving.merge_dequantized --variant dequantized --export
python -m evaluation.benchmark_export --variant reference
python -m evaluation.benchmark_export --variant merged
```

These require the trained adapter, validation set, and original adapter benchmark predictions under `artifacts/resolv-edge/`. The default merge diagnostic checks sample indices 1, 31, and 75. Use `--samples` to extend it. Full export benchmarks use 150 cases. Do not infer full-set equivalence from the three-case diagnostic.

For GGUF, provide a local llama.cpp checkout and built binaries. The recorded runtime was build **b13678**, commit prefix **8fc662071**, with CUDA 12.8. The following scripts wrap its converter, quantizer, and server without fetching dependencies:

```bash
export LLAMA_CPP_DIR=/absolute/path/to/llama.cpp
bash serving/export_gguf.sh
bash serving/run_llamacpp.sh q8_0
# In another terminal, from the repository root:
python -m evaluation.benchmark_llamacpp --variant q8_0
```

Stop the server and repeat for `bf16`, `q6_k`, and `q4_k_m`. The benchmark uses `http://127.0.0.1:8200`, context size 1,024, one parallel slot, no prompt cache, greedy generation, and a 128-token output cap. Output directories intentionally refuse overwrites in several scripts: archive or choose a clean runtime directory before rerunning.

Native throughput is separate from request latency:

```bash
"$LLAMA_CPP_DIR/build/bin/llama-bench" \
  -m artifacts/resolv-edge/exports/gguf/resolv-edge-q8_0.gguf \
  -ngl 99 -p 384 -n 48
```

The Transformers HTTP service uses the NF4 base plus the adapter:

```bash
RESOLV_EDGE_MODEL_RUN=resolv-edge-v2-targeted \
  python -m uvicorn serving.app:app --host 127.0.0.1 --port 8100
# In another terminal:
python -m evaluation.benchmark_http
```

The service validates structured predictions and returns advisory routing. It serializes GPU inference and rejects overlapping work. It does not authorize or execute merchant actions. Keep authorization, identity verification, policy enforcement, and tool execution in the surrounding application.
