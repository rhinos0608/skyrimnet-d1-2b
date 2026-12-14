# SkyrimNet d1-2B — epoch 2 LoRA baseline


**[Hugging Face model card and adapter weights](https://huggingface.co/rhinos0608/skyrimnet-d1-2b)** - see the model card for downloads, loading instructions, benchmark results and limitations. This GitHub repository contains the training and reproducibility code.

An experimental domain adaptation of [LiquidAI/d1-2B](https://huggingface.co/LiquidAI/d1-2B) for text-based SkyrimNet decision requests. This is an **adapter**, not a merged or standalone model. Original base weights are not redistributed. Training uses native decision slots and soft probability targets, not autoregressive SFT.

## Evaluation (fused backend)

Frozen OOD set: 154 requests / 294 decisions.

| Checkpoint | Accuracy | Macro family accuracy | Validation CE |
|---|---:|---:|---:|
| Base | 78.91% | 81.51% | not measured |
| Epoch 1 | 82.99% | 84.17% | 1.4357 |
| Epoch 2 | 84.35% | 84.25% | 1.4061 |

The epoch-2 checkpoint is a low-capacity baseline, not an optimized configuration. Module and rank sensitivity have not been established; broader capabilities, calibration, and general-domain regressions have not been evaluated. The benchmark is project-specific and does not establish general decision superiority. The backend change slightly affected base predictions, so the table uses the fused baseline.

## Training recipe

1,709 train examples; 156 validation examples; request-level held-out split; no truncation (151–29,217 tokens). BF16, LoRA rank 16, alpha 32, dropout 0.05, 8,798,208 trainable parameters, targets o_proj/in_proj/out_proj/w2, learning rate 6e-5, accumulation 4, seed 140126. Three epochs were planned; this artifact is after two (856 optimizer steps).

## Loading

Use a compatible Transformers/PyTorch/PEFT environment. Fetch the upstream base locally, then copy the two files in compatibility/ over the corresponding upstream Python files before loading. These are the Windows CUDA compatibility modifications used in training (memory-efficient fused SDPA, exact decision masks and model compatibility). Do not replace native decision attention with causal attention. Review the custom code before enabling trust_remote_code.

```python
import torch
from transformers import AutoModel
from peft import PeftModel

base = AutoModel.from_pretrained("./model_memory", trust_remote_code=True,
                                 dtype=torch.bfloat16).to("cuda")
engine = base.engine
engine.model = PeftModel.from_pretrained(
    engine.model, "rhinos0608/skyrimnet-d1-2b"
)
engine.model.eval()
# Use the original d1 decision API, not text generation.
```

This is the explicit engine-level loading approach used by the training implementation; the packaged remote loading path has not yet undergone a fresh end-to-end inference smoke test. The published adapter config replaces the training machine's local base path with the upstream repo ID and removes its machine-specific auto mapping; tensor contents are unchanged.

## Reproducibility and licence

Training source: https://github.com/rhinos0608/skyrimnet-d1-2b

Private dataset, item-level benchmark records, optimizer state and raw training logs are intentionally excluded. Aggregate metrics and split hashes are in metrics.json. Upstream model and modified upstream files are subject to the LFM Open License v1.0 (see LICENSE); modified files are marked. This is an independent project, not an official Liquid AI release.

## Reproducing the training run

Place the upstream snapshot in model_memory/, then copy compatibility/*.py into it. Provide the original screened dataset in dataset/audit_v1/ and frozen benchmark in dataset/benchmark_ood_v1/; these are not included. Install the package versions listed in requirements.txt; the exact CUDA build and original vendor dependencies may require separate installation. Run python -u full_train_fused.py. The script expects the original data manifest and validates input hashes before training. No data is bundled.

Model adapter: https://huggingface.co/rhinos0608/skyrimnet-d1-2b
