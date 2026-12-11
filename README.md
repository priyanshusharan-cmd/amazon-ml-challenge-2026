# Amazon ML Challenge 2026: Business Entity Resolution

**Team Quantum** · BMS College of Engineering, Bangalore

[![Leaderboard F0.5](https://img.shields.io/badge/public%20LB%20F0.5-0.970441-brightgreen)](https://github.com/priyanshusharan-cmd/amazon-ml-challenge-2026/releases/tag/v3.0.0)
[![Rank](https://img.shields.io/badge/rank-%231833-blue)](https://github.com/priyanshusharan-cmd/amazon-ml-challenge-2026/releases/tag/v3.0.0)
[![Release](https://img.shields.io/github/v/release/priyanshusharan-cmd/amazon-ml-challenge-2026)](https://github.com/priyanshusharan-cmd/amazon-ml-challenge-2026/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

Given business records from three noisy sources (US, India and France, with Indic scripts, typos, DBA names
and missing addresses), find every Source 2 / Source 3 record that refers to the same real-world business as
each Source 1 entity. Submissions are scored by **macro F0.5 per Source 1 entity**, so precision counts twice
as much as recall. Full task: [`PROBLEM_STATEMENT.md`](PROBLEM_STATEMENT.md).

## Result

| | |
|---|---|
| **Public leaderboard F0.5** | **0.970441** |
| **Rank** | **#1833** (climbed 1751 places) |
| Gain over our first leaderboard score | +0.099680 (0.870761 → 0.970441) |
| Sealed local confirmation fold | macro F0.5 0.98321 |

## Version history

Each submission is a [GitHub release](https://github.com/priyanshusharan-cmd/amazon-ml-challenge-2026/releases)
with a tag and full notes. `main` holds the final solution and the complete history of every version;
the exact code of each earlier submission is in its tag.

| release | dates (2026) | approach | local macro F0.5 | public LB F0.5 |
|---|---|---|---|---|
| [**v1.0.0**](https://github.com/priyanshusharan-cmd/amazon-ml-challenge-2026/releases/tag/v1.0.0) | Sep 25–27 | Kaggle pipeline: multi-layer blocking (inverted index, numeric anchors, char 3-gram TF-IDF) + rapidfuzz features + LightGBM | — | not recorded |
| [**v2.0.0**](https://github.com/priyanshusharan-cmd/amazon-ml-challenge-2026/releases/tag/v2.0.0) | Sep 27–28 | Rewrite: multilingual-E5 embedding retrieval on GPU + SQLite feature store + LightGBM | 0.895 | not recorded |
| [**v3.0.0**](https://github.com/priyanshusharan-cmd/amazon-ml-challenge-2026/releases/tag/v3.0.0) 🏁 | Sep 28 – Oct 2 | **Final:** Indic transliteration + per-country TF-IDF retrieval + direct-evidence LightGBM with a per-record second stage | **0.983** | **0.970441** |

Leaderboard timeline: first recorded score **0.870761** (Sep 27) → a sibling-feature experiment (E10) scored
**0.933** and was withdrawn → final **0.970441**.

## Final approach (v3.0.0)

```mermaid
flowchart LR
    A[Raw TSVs<br/>S1 · S2 · S3] --> B[Normalize<br/>Indic→Latin, legal suffixes,<br/>dba, typos, addresses]
    B --> C[Retrieve<br/>per-country TF-IDF<br/>top-10 S1 per record]
    C --> D[Features<br/>direct record↔candidate<br/>evidence]
    D --> E[LightGBM<br/>stage 1 + per-record<br/>stage 2]
    E --> F[Assign best S1<br/>if p ≥ 0.70]
    F --> G[matching_results.tsv]
```

1. **Normalization:** one transliteration table covers all 9 Indic scripts, plus a learned 526-entry
   transliteration→English dictionary (`praivet → private`). Also accent folding, US/India/France legal
   suffixes, `doing business as`, website names, leet-typo repair (`Preparat0ry`), state codes and EN/FR street
   abbreviations.
2. **Retrieval:** per country, TF-IDF on character 3-grams of the space-free name plus address tokens. GPU
   CountSketch takes the top 40, an exact re-score keeps **10 S1 candidates per record**, and **98.7%** of true links
   are retrieved.
3. **Matching:** a first-stage LightGBM uses only *direct* evidence between a record and its candidate (no
   features that depend on other records, which did not transfer to test). A per-record second stage follows,
   and each record goes to its best candidate if p ≥ 0.70, because every S2/S3 record belongs to at most one entity.
4. **Validation:** an 80/20 split by S1 entity that mirrors the leaderboard metric, a clustered wrong-branch
   stress suite, and a sealed confirmation fold opened once.

| ablation (DEV macro F0.5) | score |
|---|---|
| B0: original recipe refit | 0.97785 |
| C2: + direct-evidence features | 0.98056 |
| C3: + 2.5× training data | 0.98201 |
| **C4: + per-record second stage (final)** | **0.98322** |

The full methodology is in [`Documentation_template.md`](Documentation_template.md). Development notes and
experiment logs are in [`docs/DEVELOPMENT_NOTES.md`](docs/DEVELOPMENT_NOTES.md) and [`experiments/`](experiments/).

## Repository layout

| path | contents |
|---|---|
| `business_entity_resolution/` | **final pipeline**: `src/` (stages), `src/v2/` (final C4 model), `src/v4/` (France experiments), pinned `requirements.txt`, run guide |
| `student_resource/dataset/` | challenge train/test TSVs (Git LFS, about 2.5 GB) |
| `output/` | leaderboard files `matching_results.tsv` and `candidate_pairs.tsv` (Git LFS), plus v3/v4 experimental outputs |
| `Quantum_submission.zip` | the archive submitted to the organizers (Git LFS) |
| `Documentation_template.md` | methodology write-up submitted with the final archive |
| `experiments/` | experiment scripts, reports (`v2/`, `v3/`, `v4/`) and logs |
| `reports/` | false-positive and false-negative analysis tables |
| `entity_resolution_solution/` | the first research prototype (kept for history) |
| `make_submission.py`, `make_submission_v4.py` | build the submission archive in the required layout |
| `utils/validate_submission.py` | official format validator |
| `tests/` | unit tests for the v3 evaluation code |
| `docs/DEVELOPMENT_NOTES.md` | working notes written during the challenge |

## Getting started

```bash
git lfs install
git clone https://github.com/priyanshusharan-cmd/amazon-ml-challenge-2026.git
# code only, without the ~4.5 GB of LFS data:  GIT_LFS_SKIP_SMUDGE=1 git clone ...
```

**Requirements:** Python 3.10 and 16 GB RAM. An NVIDIA GPU is strongly recommended for retrieval (tested on an RTX 4050 6 GB).

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r business_entity_resolution/requirements.txt

cd business_entity_resolution/src
python prepare_data.py && python build_normalized.py train test
python candidates.py train test && python build_features.py train test
cd v2 && python run_v2.py 0.7                           # trains C4 and writes the submission bundle
```

The data in `student_resource/dataset/` is detected automatically; override paths with `ER_DATA_DIR`,
`ER_CACHE_DIR` and `ER_OUTPUT_DIR`. A full run takes about 4–5 hours. Each stage caches its output and resumes
after an interruption. See [`business_entity_resolution/README.md`](business_entity_resolution/README.md) for
details and validation.

## Team

- **Priyanshu Sharan** ([@priyanshusharan-cmd](https://github.com/priyanshusharan-cmd)): team lead
- **Abdulkhadar Jamadar** ([@Arsh1255](https://github.com/Arsh1255))

Released under the [MIT License](LICENSE). The challenge data belongs to the organizers.
