# Kya Pehnu? — AI Model Catalog

This catalog details every trainable model architecture in `myWardrobe-model-training` and how each maps to production in `myWardrobe`.

---

## 🧠 Supported Model Architectures (All 6)

### 1. Clothing V5 Multi-Task Classifier (`clothing_v5`) — **Primary Production Model**
- **Classes / File**: `MobileNetV3ClothingNet` (default), `ResNet18ClothingNet`, `EfficientNetB0ClothingNet` in `models/architectures/clothing_v5_model.py`
- **Production Target**: `ai-service/models/clothing_v5_model.pt`
- **Heads**:
  - `main_head`: 5 Main Categories (`UPPER_BODY`, `LOWER_BODY`, `ONE_PIECE`, `TRADITIONAL_INDIAN`, `ACCESSORIES`)
  - `subtype_head`: 30 Canonical Subtypes (see `taxonomy/clothing_v5_mapping.json`)
  - `color_head`: 10 Primary Colors (`black`, `blue`, `red`, `pink`, `yellow`, `green`, `white`, `navy`, `purple`, `maroon`)
  - `shared_head`: 512-d garment embedding
- **Input Resolution**: `224x224` RGB (`ImageNet` mean/std)
- **Loss**: `L = 1.0 * L_main + 2.0 * L_subtype + 0.5 * L_color`

### 2. Fashionpedia Multi-Task Net (`fashionpedia`) — **Attribute Prediction**
- **Class / File**: `FashionpediaMultiTaskNet` (ResNet-50) in `models/architectures/fashionpedia_model.py`
- **Production Target**: `ai-service/fashion_ai/models/fashionpedia_checkpoint.pt`
- **Heads**:
  - Category Head (10 Classes: `Tops`, `Bottoms`, `Dresses`, `Sarees`, `Ethnic Wear`, `Outerwear`, `Footwear`, `Jewellery`, `Bags`, `Accessories`)
  - Sleeve Head (5 Classes: `Sleeveless`, `Short Sleeve`, `Half Sleeve`, `Three-Quarter Sleeve`, `Full Sleeve`, `ignore_index=-1`)
  - Neckline Head (6 Classes: `V-Neck`, `Round Neck`, `Collared`, `Off-Shoulder`, `Boat Neck`, `High Neck`, `ignore_index=-1`)
- **Loss**: `L = 1.0 * L_category + 0.5 * L_sleeve + 0.5 * L_neckline`

### 3. DeepFashionVisionNet (`deep_fashion_vision`) — **Wardrobe Embedding Indexer**
- **Class / File**: `DeepFashionVisionNet` (ResNet-18) in `models/architectures/deep_fashion_vision_model.py`
- **Production Target**: `ai-service/checkpoints/deep_fashion_vision_net.pt`
- **Outputs**: 512-d L2-normalized embedding + `cat_head` (5) + `subtype_head` (30) + `color_head` (10)
- **Loss**: `L = L_category + L_subtype + L_color`

### 4. Polyvore Outfit Compatibility Ranker (`polyvore_compatibility`) — **Outfit Scoring**
- **Class / File**: `PolyvoreOutfitCompatibilityNet` in `models/architectures/polyvore_compatibility_model.py`
- **Production Target**: `ai-service/checkpoints/polyvore_outfit_compatibility_net.pt`
- **Input**: Two 512-d garment embeddings → `[emb1 * emb2, |emb1 - emb2|]` (1024-d) → MLP (`256 -> 64 -> 1 Sigmoid`)
- **Loss**: `BCELoss` (binary `compatible=1` / `incompatible=0`)

### 5. Multi-Dataset Unified Classifier (`multi_dataset`)
- **Class / File**: `MultiDatasetFashionNet` (ResNet-50) in `models/architectures/multidataset_model.py`
- **Production Target**: `ai-service/fashion_ai/models/multi_dataset_checkpoint.pt`
- **Heads**:
  - Category Head (10 Canonical Categories)
  - Ethnic Subtype Head (5 Subtypes: `Saree`, `Kurti`, `Lehenga`, `Dupatta`, `Anarkali`, `ignore_index=-1` for non-ethnic items)
- **Loss**: `L = 1.0 * L_category + 0.5 * L_ethnic`

### 6. IndoFashion Ethnic Classifier (`indofashion`) — **Non-Commercial Research Only**
- **Class / File**: `IndoFashionResNet` (ResNet-50) in `models/architectures/indofashion_model.py`
- **Production Target**: Internal Research / Evaluation Benchmark Only (per non-commercial dataset license)
- **Head**: 15 Indian Ethnic Garment Classes
- **Loss**: `CrossEntropyLoss`

---

## 📊 Acceptance & Baseline Benchmarks

| Model Key | Min Target Top-1 Acc | Min Target Macro-F1 | Max CPU Latency | Approx Checkpoint Size |
| :--- | :--- | :--- | :--- | :--- |
| **`clothing_v5`** (`MobileNetV3`) | ≥ 90.0% (Main) / Improv. over 34.4% Subtype | ≥ 0.8800 (target) | ≤ 300 ms (~25 ms) | ~25 MB |
| **`fashionpedia`** | ≥ 90.0% | ≥ 0.8800 | ≤ 300 ms (~120 ms) | ~98 MB |
| **`deep_fashion_vision`** | ≥ 90.0% (Main) | ≥ 0.8800 | ≤ 300 ms (~45 ms) | ~45 MB |
| **`polyvore_compatibility`** | ≥ 90.0% Pairwise Acc | ≥ 0.8800 | ≤ 300 ms (~2 ms) | ~1.2 MB |
| **`multi_dataset`** | ≥ 90.0% | ≥ 0.8800 | ≤ 300 ms (~118 ms) | ~98 MB |
| **`indofashion`** *(Research)* | ≥ 88.5% | ≥ 0.8620 | ≤ 300 ms (~115 ms) | ~97 MB |
