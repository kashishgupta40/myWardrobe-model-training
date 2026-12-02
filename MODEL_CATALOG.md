# Kya Pehnu? — AI Model Catalog

This catalog details the computer vision models, neural network architectures, and performance baselines supported in `myWardrobe-model-training`.

---

## 🧠 Model Architectures

### 1. Fashionpedia Multi-Task Net (`FashionpediaMultiTaskNet`)
- **Backbone**: ResNet-50 (Pretrained on ImageNet)
- **Heads**:
  - Category Classifier Head (10 Canonical Categories)
  - Sleeve Type Head (5 Classes: Sleeveless, Short, Half, Three-Quarter, Full)
  - Neckline Head (6 Classes: V-Neck, Round, Collared, Off-Shoulder, Boat, High)
- **Input Resolution**: 224x224 RGB
- **Loss Function**: `L_total = L_category + 0.5 * L_sleeve + 0.5 * L_neckline`

### 2. IndoFashion Ethnic Classifier (`IndoFashionResNet`)
- **Backbone**: ResNet-50
- **Head**: 15 Indian Ethnic Garment Classes (`saree`, `women_kurta`, `kurta_men`, `lehenga`, `leggings_and_salwars`, `dupattas`, `sherwanis`, `nehru_jackets`, `dhoti_pants`, `palazzos`, `blouse`, `gowns`, `petticoats`, `mojaris_women`, `mojaris_men`)
- **Input Resolution**: 224x224 RGB
- **Loss Function**: Cross-Entropy Loss

### 3. Multi-Dataset Classifier (`MultiDatasetFashionNet`)
- **Backbone**: ResNet-50
- **Heads**:
  - Category Classifier Head (10 Canonical Categories)
  - Ethnic Subtype Head (5 Subtypes: Saree, Kurti, Lehenga, Dupatta, Anarkali)
- **Input Resolution**: 224x224 RGB
- **Loss Function**: `L_total = L_category + 0.5 * L_ethnic`

---

## 📊 Baseline Performance Benchmarks

| Model Name | Category Top-1 Acc | Macro-F1 | Max Latency (CPU) | Checkpoint Size |
| :--- | :--- | :--- | :--- | :--- |
| **Fashionpedia Baseline** | 92.8% | 0.8940 | 120ms | ~98 MB |
| **IndoFashion Baseline** | 88.5% | 0.8620 | 115ms | ~97 MB |
| **Multi-Dataset Baseline** | 91.2% | 0.8810 | 118ms | ~98 MB |

---

## 🔄 Candidate Evaluation Requirement
Any proposed candidate model must achieve:
- Equal or higher Top-1 Accuracy than the baseline.
- Macro-F1 Improvement of at least +0.005.
- CPU Inference Latency < 300ms per image crop.
- Zero NaN or exploding gradient occurrences during training.
