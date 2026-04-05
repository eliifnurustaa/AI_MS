# AI-MS: Yapay Zeka Destekli Biyolojik Temel Modellerin Multipl Skleroz Araştırmalarına Uyarlanması

**AI-Powered Biological Foundation Models for Multiple Sclerosis Research:
A Comprehensive Analysis through AlphaFold, ESMFold, and Meta TRIBE v2**

---

## Genel Bakış / Overview

Bu proje, yapay zeka tabanlı biyolojik temel modellerin (foundation models) Multipl Skleroz (MS) araştırmalarına uyarlanmasını kapsamlı bir şekilde analiz eden bir araştırma çerçevesidir. Protein katlanma tahmininden (AlphaFold2/3, ESMFold, OmegaFold), hücresel etkileşim ağı analizine (BriFin modeli), de novo terapötik protein tasarımına (ESM-3) ve fonksiyonel nörogörüntülemeye (Meta TRIBE v2) kadar uzanan çok ölçekli bir yaklaşım sunar.

This project is a comprehensive research framework analyzing the adaptation of AI-powered biological foundation models for Multiple Sclerosis (MS) research. It provides a multi-scale approach spanning from protein folding prediction (AlphaFold2/3, ESMFold, OmegaFold), cellular interaction network analysis (BriFin model), de novo therapeutic protein design (ESM-3), to functional neuroimaging (Meta TRIBE v2).

## Modüller / Modules

### 1. Protein Yapı Tahmini / Protein Structure Prediction (`protein_structure`)
AlphaFold2, ESMFold ve OmegaFold modellerinin MS ile ilişkili proteinler üzerindeki karşılaştırmalı performans analizi. 1.337 protein zinciri üzerinde yapılan benchmark sonuçları (TM-Score, GDT-TS, RMSD, pLDDT).

### 2. MBP Modelleme / MBP Modeling (`mbp_modeling`)
Miyelin Temel Proteini'nin (MBP) İntrinsik Düzensiz Protein (IDP) yapısının analizi. Membran bağlı sarmal bölgelerin (T33-D46, V83-T92, Y142-L154) tespiti ve immünodominant epitop haritalama.

### 3. İmmünogenetik / Immunogenetics (`immunogenetics`)
HLA-DRB1*15:01 (HLA-DR2) allelinin MBP85-99 peptidi ile bağlanma mekanizması. P4 cebi analizi (DRβ-71 Ala), ankraj kalıntıları ve moleküler taklit (molecular mimicry) simülasyonu.

### 4. Ağ Analizi / Network Analysis (`network_analysis`)
BriFin modelinden ilham alan oligodendrosit-makrofaj PPI ağ analizi. Tam Sayılı Doğrusal Programlama (ILP), PageRank ve Arasallık merkeziliği ile köprü protein tespiti (ITGB1, HSP90AA1, TFRC).

### 5. İlaç Tasarımı / Drug Design (`drug_design`)
ESM-3 tabanlı de novo nanobody tasarım boru hattı. Remiyelinizasyon inhibitörlerini (Tfii-i, CEMIP) hedefleyen terapötik proteinler ve Kan-Beyin Bariyeri (BBB) nanotaşıyıcı sistemleri.

### 6. Nörogörüntüleme / Neuroimaging (`neuroimaging`)
Meta TRIBE v2 mimarisinin basitleştirilmiş simülasyonu. MS lezyon maskeleme, fonksiyonel yeniden düzenlenme ve beyin bağlantısallık analizi.

### 7. MS Sınıflandırma / MS Classification (`ms_classification`)
sNfL biyobelirteci ve MRI özellikleri kullanarak MS hastalarının iki biyolojik alt tipe (agresif vs stabil) sınıflandırılması.

## Kurulum / Installation

```bash
# Clone the repository
git clone https://github.com/eliifnurustaa/AI_MS.git
cd AI_MS

# Install in development mode
pip install -e ".[dev]"

# Or install dependencies directly
pip install -r requirements.txt
```

**Gereksinimler / Requirements:** Python >= 3.10

## Kullanım / Usage

```python
# Protein structure comparison
from ai_ms.protein_structure.comparison import ModelBenchmark
benchmark = ModelBenchmark()
print(benchmark.to_dataframe())

# MBP disorder analysis
from ai_ms.mbp_modeling.disorder_analysis import compute_disorder_score
from ai_ms.protein_structure.sequences import MBP_HUMAN_18_5KDA
scores = compute_disorder_score(MBP_HUMAN_18_5KDA)

# BriFin network analysis
from ai_ms.network_analysis.ppi_network import build_oligodendrocyte_macrophage_network
from ai_ms.network_analysis.bridge_detection import detect_bridge_proteins
G = build_oligodendrocyte_macrophage_network()
bridges = detect_bridge_proteins(G)

# De novo nanobody design
from ai_ms.drug_design.nanobody_design import generate_nanobody_candidates
candidates = generate_nanobody_candidates("Tfii-i", n_candidates=5)

# TRIBE v2 brain simulation
from ai_ms.neuroimaging.tribe_model import TRIBEv2Simulator
tribe = TRIBEv2Simulator()
response = tribe.predict_brain_response(stimulus_type="text", text="MS patient cognitive test")

# MS subtype classification
from ai_ms.ms_classification.subtype_classifier import train_subtype_classifier
result = train_subtype_classifier(n_patients=200)
print(f"AUC-ROC: {result.auc_roc}")
```

## Testler / Tests

```bash
pytest tests/ -v
```

## Proje Yapısı / Project Structure

```
AI_MS/
├── src/ai_ms/
│   ├── config.py                  # Proje yapılandırması / Project config
│   ├── protein_structure/         # AlphaFold/ESMFold/OmegaFold analizi
│   ├── mbp_modeling/              # MBP IDP analizi ve epitop haritalama
│   ├── immunogenetics/            # HLA-DRB1*15:01 kompleks modelleme
│   ├── network_analysis/          # BriFin PPI ağ analizi
│   ├── drug_design/               # De novo nanobody ve BBB taşıma
│   ├── neuroimaging/              # TRIBE v2 beyin simülasyonu
│   ├── ms_classification/         # MS alt tip sınıflandırma
│   └── utils/                     # Paylaşılan yardımcı araçlar
├── notebooks/                     # Jupyter notebook'lar
├── tests/                         # Birim testleri
├── data/                          # Veri dizini
└── requirements.txt
```

## Temel Bulgular / Key Findings (from the Report)

| Metrik | AlphaFold2 | ESMFold | OmegaFold |
|--------|-----------|---------|-----------|
| Medyan TM-Score | 0.96 | 0.95 | 0.93 |
| Medyan GDT-TS (%) | 94 | 90 | 89 |
| Medyan RMSD (Å) | 1.30 | 1.74 | 1.98 |
| Medyan pLDDT | 92.65 | 87.40 | 89.00 |
| Göreli Hız | 1x | 20x | 15x |

## Kaynaklar / References

1. AlphaFold2 - Jumper et al., Nature 2021
2. ESMFold - Lin et al., Science 2023
3. ESM-3 - EvolutionaryScale, 2024
4. AlphaFold 3 - Abramson et al., Nature 2024
5. TRIBE v2 - Meta FAIR, 2026
6. BriFin - Yazıcı et al., Bilkent University
7. MBP IDP Structure - Bhaskaran et al., PMC 2022
8. HLA-DRB1*15:01 Crystal Structure - Smith et al., 1998

## Lisans / License

MIT License
