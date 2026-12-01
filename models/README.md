# Models

Place official ACE-Step 1.5 checkpoints here (not included in repo):

```
models/
  acestep-v15-turbo/        (or -base / -sft / xl variants)
  Qwen3-Embedding-0.6B/
  acestep-5Hz-lm-0.6B/      (or -1.7B / -4B)
  vae/
```

Verify SHA256 against CHECKPOINT_LOCK_MANIFEST.md before use:
`studio verify --model-dir models`
