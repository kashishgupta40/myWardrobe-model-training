# Model Approval & Production Integration Guide

This document specifies the exact owner review and integration workflow required before any candidate model trained in this repository can be promoted to production in the main Kya Pehnu? application.

---

## 🏛️ Approval Workflow

```mermaid
graph TD
    A[Contributor submits PR with Candidate Package] --> B[Automated GitHub Actions Validation]
    B --> C[Owner Reviews Metrics & Evaluation Report]
    C --> D[Owner Clones & Runs Independent Evaluation]
    D --> E[Owner Executes Production Integration Process]
    E --> F[Deployed to Production AI Service]
```

---

## 📋 Integration Steps (Owner Only)

After approving a candidate submission:

1. **Download & Verify Candidate Checkpoint**:
   ```bash
   python scripts/evaluate/evaluate_candidate.py --checkpoint candidate.pt
   ```
   Confirm SHA-256 hash matches submission manifest.

2. **Assign Version Number**:
   Assign a new semantic model version (e.g., `FashionpediaMultiTaskNet-v2.1.0`).

3. **Deploy to Main Application**:
   - Copy candidate checkpoint into `ai-service/fashion_ai/checkpoints/` in the main application repository.
   - Update model manifest (`fashionpedia_model_manifest.json` or `indofashion_model_manifest.json`).

4. **Smoke Test Production AI Service**:
   ```bash
   cd ai-service
   python test_taxonomy.py
   python test_fashionpedia_mapper.py
   ```

5. **Rollback Strategy**:
   If inference errors or regressions occur, revert the active checkpoint path in `ai-service/fashion_ai/models/model_registry.py` to the previous production version.
