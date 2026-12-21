# 🤖 AI-Based Fault Detection for Wind-Turbine Systems

**Multi-paradigm AI for automated fault detection on wind-turbine SCADA data, with uncertainty quantification.**

[![Status](https://img.shields.io/badge/Status-Manuscript_under_review_(IJRER)-B8860B?style=flat-square)](https://sajjad-shawon.vercel.app)
[![Author](https://img.shields.io/badge/Author-Sajjad_Hossain_Shawon-0B2C4A?style=flat-square)](https://github.com/engineersajjadhossainbd)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0009--0497--5335-A6CE39?style=flat-square&logo=orcid&logoColor=white)](https://orcid.org/0009-0009-0497-5335)

> ⚠️ **Repository status:** This is a research showcase repository. The associated manuscript is currently **under peer review**, so the manuscript dataset is not redistributed; a synthetic-data implementation is included below. Nothing in this repository should be read as published results beyond what is stated below.

## 📌 Overview

Wind turbines generate continuous SCADA (Supervisory Control and Data Acquisition) telemetry, but turning that stream into reliable early fault warnings is difficult: faults are rare, labels are scarce, and operators need to know how much to trust an alarm. This project studies a **multi-paradigm AI approach** that combines self-supervised learning, digital-twin modeling, graph learning, and uncertainty quantification for automated fault detection in renewable-energy systems.

The work was carried out during my tenure as **Research Associate (Part-time) at the Global Research Institute of Engineering & Technology (GRIET), Bangladesh (Nov 2025 – Nov 2026)**, and forms the basis of the manuscript:

> **Fault Detection in Renewable Energy Systems Using AI Algorithms**
> *International Journal of Renewable Energy Resources (IJRER)* — under peer review, submitted August 2026.

## 🎯 Problem

- Faults in wind-turbine operation are **rare events**, so supervised labels are limited and class imbalance is severe.
- Single-model detectors can be confident and wrong; maintenance decisions need **uncertainty estimates**, not just alarms.
- Sensors interact — a fault signature is often a *relationship* between channels, not a single threshold crossing.

## 🔬 Approach

- **Data:** Wind-turbine SCADA dataset of **50,530 ten-minute observations (2018)**.
- **Fault labeling:** A physics-based **Power Deviation Index (PDI)** used to derive fault labels, with **13.5% fault prevalence** in the labeled data.
- **Four modeling contributions studied:**
  1. **SimCLR contrastive learning** for unsupervised fault detection (reported ROC-AUC: **0.909** in the manuscript).
  2. **Digital Twin predictive model** for anomaly detection (reported AUC: **0.857**).
  3. **Graph Attention Network (GAT)** to model inter-sensor relationships.
  4. **Monte Carlo Dropout ensemble** for epistemic uncertainty quantification (reported F1: **1.000**, ROC-AUC: **1.000** on the study setup).

These figures are as reported in the under-review manuscript and are presented here for research context; they will be updated to the final published values if/when the paper is accepted.

## 🛠️ Tools & Skills

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)

Python · Machine Learning · SCADA analytics · Anomaly detection · Self-supervised learning · Graph learning · Uncertainty quantification · Predictive maintenance

## 📍 Status

- ✅ Research conducted and manuscript completed
- 🔄 Manuscript **under peer review** at IJRER (submitted August 2026)
- ⏳ Code/data release planned after review, subject to dataset licensing

## 🔗 Links

- 🌐 Portfolio: [sajjad-shawon.vercel.app](https://sajjad-shawon.vercel.app)
- 🔬 ResearchGate: [Sajjad Shawon](https://www.researchgate.net/profile/Sajjad-Shawon)
- 🆔 ORCID: [0009-0009-0497-5335](https://orcid.org/0009-0009-0497-5335)
- ✉️ Contact: [engineer.sajjad.hossain.bd@gmail.com](mailto:engineer.sajjad.hossain.bd@gmail.com)

---

*Part of my research program on AI-based fault detection and predictive maintenance for critical energy and telecom infrastructure.*

---

## 💻 Code in this repository

Runnable Python implementation of the method pipeline on a **synthetic SCADA simulator** (the manuscript dataset itself is not redistributed):

- `src/wind_fault/simulator.py` — physics power curve, autocorrelated wind, sensor channels, injected labelled faults (gearbox overheat, blade imbalance, pitch fault, sensor drift), Power Deviation Index
- `src/wind_fault/models.py` — PDI rule vs IsolationForest (healthy-only training) vs MLP classifier, time-ordered split
- `src/wind_fault/cli.py` — generate data → train/evaluate → `results/metrics.json` + `results/results.png`

```bash
pip install -r requirements.txt
python examples/run_demo.py
python -m pytest tests/ -q
```

### Example results (simulated data, 20,000 records, seed 42)

![Results](results/results.png)

| Model | ROC-AUC | F1 | Precision | Recall |
|---|---|---|---|---|
| PDI rule | 0.902 | 0.670 | 0.762 | 0.598 |
| IsolationForest | 0.878 | 0.598 | 0.549 | 0.658 |
| MLP classifier | 1.000 | 0.996 | 1.000 | 0.993 |

> Synthetic faults are more separable than real SCADA faults, so these numbers validate the pipeline — they are **not** claimed as real-turbine performance. Manuscript figures are reported separately above.

MIT licensed — see [LICENSE](LICENSE).
