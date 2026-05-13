# LLM-Based Requirements Evolution

A three-stage Large Language Model framework for supporting requirements evolution in evolving cyber-physical-social systems (e-CPSS), evaluated under three prompting strategies across six manufacturing change scenarios.

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/python-3.9+-blue.svg">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-green.svg">
  <img alt="Status" src="https://img.shields.io/badge/status-research-orange.svg">
</p>

---

## Overview

When a cyber-physical-social system changes, the requirements that govern it must change too. Engineers must trace how a change propagates across a requirement set, judge which requirements are genuinely affected, and decide whether each should be revised, confirmed stable, or retired. This repository contains the implementation of a structured Large Language Model framework that supports this task and the full evaluation methodology accompanying the IDETC/CIE 2026 paper *LLM-Based Requirements Evolution for Evolving Cyber-Physical Social System: A Change Propagation Framework*.

The framework decomposes requirements evolution into three sequential stages and evaluates the model under zero-shot, chain-of-thought, and few-shot prompting strategies, with stage-level accuracy, cascade effects, requirement refinement quality, and consistency across repeated runs all reported separately.

---

## Framework

```
   ┌─────────────────────────────┐
   │   Stage 1: Interpretation   │   chain-of-thought, fixed
   │   (change → structured)     │
   └─────────────┬───────────────┘
                 │
   ┌─────────────▼───────────────┐
   │   Stage 2: Impact ID        │   zero-shot / cot / few-shot
   │   (which reqs are affected) │
   └──────┬──────────────┬───────┘
          │              │
   ┌──────▼─────┐ ┌──────▼──────┐
   │ Stage 3A   │ │ Stage 3B    │
   │ predicted  │ │ ground truth│
   │ path       │ │ path        │
   └──────┬─────┘ └──────┬──────┘
          │              │
          └──────┬───────┘
                 ▼
         Cascade Penalty
```

**Stage 1: Change Interpretation.** Parses the natural-language change description into a structured representation (component changed, change type, new capabilities, system-level implications).

**Stage 2: Impact Identification.** For each baseline requirement, decides whether the change reaches it and classifies the impact as direct or indirect.

**Stage 3: Requirement Refinement.** Assigns one of three actions to each affected requirement (modify, remain, deprecate) and writes updated text where modification is warranted. Runs twice per evaluation: once on the Stage 2 predicted set (Stage 3A) and once on the ground-truth set (Stage 3B), so cascade effects can be measured.

**Stage 4 (diagnostic).** Post-hoc error characterisation that fires only when Stage 2 produces a false positive or false negative.

---

## Test Problem

A smart manufacturing assembly cell governed by 20 baseline requirements across four categories: Safety (S1–S5, weight 4), Performance (P1–P5, weight 2), Quality (Q1–Q5, weight 2), and Operational (O1–O5, weight 1).

Six change scenarios:

| ID | Scenario | Change Type |
|----|----------|-------------|
| S1 | Conveyor Replacement | hardware replacement |
| S2 | Second Assembly Robot | system addition |
| S3 | Regulatory Force Limiting | regulatory imposition |
| S4 | Manual Rework Station Removal | component removal (deprecate) |
| S5 | Vision System Downgrade | capability degradation |
| S6 | Throughput Increase Mandate | soft mandate (remain) |

---

## Evaluation Metrics

| Metric | Description |
|---|---|
| Precision / Recall / F1 | Standard Stage 2 accuracy |
| Weighted F1 | Category-weighted F1; Safety errors penalised 4× operational |
| Hallucinations | Requirement IDs returned that do not exist in the baseline set |
| Action Agreement (%) | Stage 3 action accuracy on the predicted path |
| Action Agreement GT (%) | Stage 3 action accuracy on the ground-truth path |
| Cascade Penalty | GT − Predicted; positive means Stage 2 errors hurt Stage 3 |
| Avg Quality / Min Quality | LLM-as-judge scores (1–5) on true-positive modifications |
| Mean F1 / Std F1 | Consistency across three repeated Stage 2 runs |
| Exact Match Rate (%) | Proportion of repeated runs producing identical predicted sets |

---

## Repository Structure

```
.
├── llm_requirements_evolution.py    Main evaluation script
├── requirements.txt                  Python dependencies (pip)
├── environment.yml                   Conda environment specification
├── .env.example                      Environment variable template
├── .gitignore
├── README.md
└── LICENSE
```

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/MayankBhalerao/llm-requirements-evolution.git
cd llm-requirements-evolution
```

### 2. Create a Python environment

**Using conda:**

```bash
conda env create -f environment.yml
conda activate llm-reqs
```

**Using pip:**

```bash
python -m venv venv
source venv/bin/activate          # macOS / Linux
# or:  venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

### 3. Configure your API key

Copy the example environment file and add your NVIDIA NIM API key:

```bash
cp .env.example .env
# Then edit .env and set NVIDIA_API_KEY
```

Alternatively, export it directly:

```bash
export NVIDIA_API_KEY="your-key-here"        # macOS / Linux
set NVIDIA_API_KEY=your-key-here             # Windows cmd
```

---

## Usage

Run the full evaluation pipeline:

```bash
python llm_requirements_evolution.py
```

The script will:

1. Pre-compute Stage 1 outputs for all six scenarios (cached).
2. Run the 18 primary evaluations (6 scenarios × 3 strategies).
3. Run the consistency analysis (3 repeated Stage 2 runs per combination).
4. Print the summary results, consistency analysis, error analysis, and per-requirement quality tables.

Expected runtime: 15–25 minutes.

---

## Configuration

| Variable | Default | Notes |
|---|---|---|
| `NVIDIA_API_KEY` | none | required; obtain from NVIDIA NIM |
| `MODEL` | `openai/gpt-oss-120b` | set inside the script |
| `CONSISTENCY_RUNS` | 3 | number of repeated Stage 2 runs per (scenario, strategy) |
| temperature | 0 | fixed throughout the evaluation |

---

## License

Released under the MIT License. See [LICENSE](LICENSE).
