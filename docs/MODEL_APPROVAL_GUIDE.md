# Model Approval & Production Integration Guide (Owner Only)

This guide defines how the repository owner pulls reviewed contributor submissions from `myWardrobe-model-training` and promotes them into the main `myWardrobe` application.

---

## 🏛️ Approval Workflow

```mermaid
graph TD
    A[Contributor opens PR in myWardrobe-model-training] --> B[CI validates tests + LFS SHA-256]
    B --> C[Owner pulls PR & runs evaluate_candidate.py]
    C --> D[Owner merges PR into myWardrobe-model-training main]
    D --> E[Owner copies verified .pt to exact target in myWardrobe]
    E --> F[Owner smoke-tests ai-service & commits to myWardrobe]
```

---

## 📋 Owner Verification & Promotion Steps

### 1. Pull & Independently Evaluate Candidate
```bash
git lfs pull
python scripts/evaluate/evaluate_candidate.py --checkpoint submissions/clothing_v5_v1.pt --manifest datasets/manifests/clothing_v5_manifest.csv --split test
```
Verify:
- `stateDictVerified` is `true`
- `isMockCheckpoint` is `false`
- `checkpointSha256` matches `submissions/clothing_v5_v1.json`
- Latency and validation/test metrics meet production goals

### 2. Copy Verified `.pt` Files to Exact `myWardrobe` Targets

| `modelKey` | Source in `myWardrobe-model-training` | Exact Target Path in `myWardrobe` | Loading Format Note |
| :--- | :--- | :--- | :--- |
| **`clothing_v5`** | `submissions/clothing_v5_v1.pt` | `ai-service/models/clothing_v5_model.pt` | Loaded directly via `ckpt["model_state_dict"]` by `fashion_pipeline.py` |
| **`fashionpedia`** | `submissions/fashionpedia_v1.pt` | `ai-service/fashion_ai/models/fashionpedia_checkpoint.pt` | Loaded directly via `checkpoint["model_state_dict"]` by `fashionpedia_model.py` |
| **`multi_dataset`** | `submissions/multi_dataset_v1.pt` | `ai-service/fashion_ai/models/multi_dataset_checkpoint.pt` | Resumable checkpoint format (`model_state_dict`) |
| **`deep_fashion_vision`** | `submissions/deep_fashion_vision_v1.pt` | `ai-service/checkpoints/deep_fashion_vision_net.pt` | If a legacy script calls `load_state_dict(torch.load(path))` directly without `["model_state_dict"]`, extract state dict with the snippet below |
| **`polyvore_compatibility`** | `submissions/polyvore_compatibility_v1.pt` | `ai-service/checkpoints/polyvore_outfit_compatibility_net.pt` | Same as above (extract `model_state_dict` if raw state_dict loader is used) |
| **`indofashion`** | `submissions/indofashion_v1.pt` | **Do NOT deploy commercially** | Non-commercial research/eval benchmark only |

Optional raw `state_dict` export snippet (only needed for legacy `run_master_training_pipeline.py` consumers expecting un-wrapped weights):
```python
import torch
ckpt = torch.load("submissions/deep_fashion_vision_v1.pt", map_location="cpu", weights_only=False)
torch.save(ckpt["model_state_dict"], "../myWardrobe/ai-service/checkpoints/deep_fashion_vision_net.pt")
```

### 3. Smoke Test in `myWardrobe`
```bash
cd ../myWardrobe/ai-service
python -m unittest tests/test_taxonomy.py tests/test_fashionpedia_mapper.py tests/test_v5_2_real_world_pipeline.py -v
```
