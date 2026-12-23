<div align="center">

<img src="assets/hero.svg" alt="Business Entity Resolution: Amazon ML Challenge 2026, Team Quantum" width="100%"/>

<br/>

<a href="https://github.com/priyanshusharan-cmd/amazon-ml-challenge-2026/releases/tag/v3.0.0"><img src="https://img.shields.io/badge/leaderboard%20F0.5-0.970441-ffb547?style=for-the-badge&labelColor=0a0f1f" alt="Leaderboard F0.5 0.970441"/></a>
<a href="https://github.com/priyanshusharan-cmd/amazon-ml-challenge-2026/releases/tag/v3.0.0"><img src="https://img.shields.io/badge/rank-%231833-2dd4bf?style=for-the-badge&labelColor=0a0f1f" alt="Rank #1833"/></a>
<a href="https://github.com/priyanshusharan-cmd/amazon-ml-challenge-2026/releases"><img src="https://img.shields.io/github/v/release/priyanshusharan-cmd/amazon-ml-challenge-2026?style=for-the-badge&labelColor=0a0f1f&color=a78bfa" alt="Latest release"/></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-94a3b8?style=for-the-badge&labelColor=0a0f1f" alt="MIT License"/></a>

<br/>

<img src="https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10"/>
<img src="https://img.shields.io/badge/LightGBM-gradient%20boosting-9BE15D?style=flat-square" alt="LightGBM"/>
<img src="https://img.shields.io/badge/PyTorch-GPU%20retrieval-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch"/>
<img src="https://img.shields.io/badge/Polars-streaming-CD792C?style=flat-square&logo=polars&logoColor=white" alt="Polars"/>
<img src="https://img.shields.io/badge/rapidfuzz-string%20similarity-6E56CF?style=flat-square" alt="rapidfuzz"/>

<br/><br/>

**[The problem](#-the-problem)** · **[Results](#-results)** · **[How it works](#%EF%B8%8F-how-it-works)** · **[Versions](#-versions)** · **[Quick start](#-quick-start)** · **[User manual](docs/USER_MANUAL.md)** · **[Team](#-team)**

</div>

<br/>

<img src="assets/stats.svg" alt="Leaderboard F0.5 0.970441, rank #1833, candidate recall 98.7%, local confirmation F0.5 0.98321" width="100%"/>

## 🧩 The problem

Business listings arrive from **three sources**. The same shop can show up as `SHARMA TRADERS PVT LTD`,
`sharmatraders.com`, `Sharma Tr4ders`, or in Devanagari, Tamil or Bengali script, and then there are
look-alikes that share a name but are a different business. For every **Source 1** entity, the task is to find
every **Source 2 / Source 3** record that is the same real-world business.

- **Scale:** about 1.7M Source 1 entities and 10M Source 2/3 records in the test set
- **Countries:** US, India, and **France**, which appears only in the test set and has no training labels
- **Metric:** macro **F0.5** per Source 1 entity, so a wrong match costs twice as much as a missed one

The full statement is in [`PROBLEM_STATEMENT.md`](PROBLEM_STATEMENT.md).

## 🏆 Results

<img src="assets/timeline.svg" alt="Version history and leaderboard journey: first score 0.870761, E10 0.933 withdrawn, final 0.970441" width="100%"/>

| metric | result |
|:--|:--|
| **Public leaderboard F0.5** | **0.970441** · rank **#1833** (climbed 1,751 places) |
| **Gain over our first leaderboard score** | **+0.099680** (0.870761 → 0.970441) |
| **Sealed confirmation fold** | macro F0.5 **0.98321** vs 0.97787 for the baseline recipe (Δ +0.0053, 95% CI [+0.0051, +0.0055]) |
| **Candidate recall** | **98.7%** of true links reach the top 10 (India 98.3%, US 98.9%, Indic scripts 99.4%) |

> [!NOTE]
> **Lesson learned:** a sibling-feature model (E10) reached 0.987 locally but scored **0.933** on the leaderboard,
> so we withdrew it. Features that look at *other* records did not transfer to the test distribution. The final model
> uses only direct record ↔ candidate evidence.

## ⚙️ How it works

<img src="assets/pipeline.svg" alt="Pipeline: normalize, retrieve, features, LightGBM two-stage, assign" width="100%"/>

<table>
<tr><td width="50%" valign="top">

**1 · Normalize**<br/>
One transliteration table covers all **9 Indic scripts**, and a learned 526-entry dictionary maps them to English
(`praivet → private`). Also handles accents, US/India/France legal suffixes, `doing business as`, website names,
leet typos (`Preparat0ry`), state codes and EN/FR street abbreviations.

</td><td width="50%" valign="top">

**2 · Retrieve**<br/>
Per country: TF-IDF on character 3-grams of the space-free name, plus address tokens. GPU CountSketch picks the
top 40 and an exact re-score keeps **10 Source 1 candidates** per record.

</td></tr>
<tr><td valign="top">

**3 · Features → 4 · LightGBM**<br/>
A first stage scores each record ↔ candidate pair on direct evidence only: rapidfuzz similarities, token and
house-number overlap, and what differs. A **per-record second stage** then compares a record's candidates
with each other.

</td><td valign="top">

**5 · Assign**<br/>
Every Source 2/3 record belongs to at most one entity, so each record goes to its single best candidate if
p ≥ 0.70. Everything else stays unmatched.

</td></tr>
</table>

<details>
<summary><b>Ablation: how the final model was built</b></summary>
<br/>

| step | DEV macro F0.5 |
|:--|:--:|
| B0: original recipe refit | 0.97785 |
| C1: without the population feature | 0.97791 |
| C2: + direct-evidence features | 0.98056 |
| C3: + 2.5× training data | 0.98201 |
| **C4: + per-record second stage (final)** | **0.98322** |

The threshold is stable: F0.5 = 0.98312 / 0.98322 / 0.98321 / 0.98306 at t = 0.65 / 0.70 / 0.75 / 0.80.
The full methodology is in [`Documentation_template.md`](Documentation_template.md).

</details>

## 🚀 Versions

Every submission is a tagged [release](https://github.com/priyanshusharan-cmd/amazon-ml-challenge-2026/releases)
with its own notes. `main` holds the final solution and the full history of all three versions.

| release | when | approach | local F0.5 | leaderboard |
|:--|:--|:--|:--:|:--:|
| [**v1.0.0**](https://github.com/priyanshusharan-cmd/amazon-ml-challenge-2026/releases/tag/v1.0.0) | Sep 25–27 | Kaggle pipeline: multi-layer blocking (inverted index, numeric anchors, char 3-gram TF-IDF), rapidfuzz features, LightGBM | — | not recorded |
| [**v2.0.0**](https://github.com/priyanshusharan-cmd/amazon-ml-challenge-2026/releases/tag/v2.0.0) | Sep 27–28 | Rewrite: multilingual-E5 embedding retrieval on GPU, SQLite feature store, LightGBM | 0.895 | not recorded |
| [**v3.0.0** 🏁](https://github.com/priyanshusharan-cmd/amazon-ml-challenge-2026/releases/tag/v3.0.0) | Sep 28 – Oct 2 | **Final:** Indic transliteration, per-country TF-IDF, direct-evidence two-stage LightGBM | **0.983** | **0.970441** |

## ⚡ Quick start

```bash
git lfs install
git clone https://github.com/priyanshusharan-cmd/amazon-ml-challenge-2026.git
cd amazon-ml-challenge-2026
# code only (skip ~4.5 GB of LFS data): prefix the clone with GIT_LFS_SKIP_SMUDGE=1, run `git lfs pull` later
```

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r business_entity_resolution/requirements.txt

cd business_entity_resolution/src
python prepare_data.py && python build_normalized.py train test
python candidates.py train test && python build_features.py train test
cd v2 && python run_v2.py 0.7   # train C4, write the submission
```

**Needs:** Python 3.10 and 16 GB RAM. An NVIDIA GPU is strongly recommended (tested on an RTX 4050, 6 GB).
A full run takes about 4–5 hours, and every stage caches its output and resumes after an interruption. The data in
`student_resource/dataset/` is found automatically; override paths with `ER_DATA_DIR`, `ER_CACHE_DIR` and
`ER_OUTPUT_DIR`. More detail is in [`business_entity_resolution/README.md`](business_entity_resolution/README.md).

<details>
<summary><b>📁 Repository layout</b></summary>
<br/>

| path | contents |
|:--|:--|
| `business_entity_resolution/` | **final pipeline**: `src/` stages, `src/v2/` final C4 model, `src/v4/` France experiments |
| `student_resource/dataset/` | challenge train/test TSVs (Git LFS, ~2.5 GB) |
| `output/` | leaderboard files `matching_results.tsv` and `candidate_pairs.tsv` (Git LFS), plus v3/v4 outputs |
| `Quantum_submission.zip` | the archive submitted to the organizers (Git LFS) |
| `Documentation_template.md` | methodology write-up submitted with the final archive |
| `experiments/` | experiment scripts, reports (`v2/`, `v3/`, `v4/`) and logs |
| `reports/` | false-positive and false-negative analysis tables |
| `entity_resolution_solution/` | the first research prototype |
| `make_submission.py` | builds the submission archive in the required layout |
| `utils/validate_submission.py` | official format validator |
| `tests/` | unit tests |
| `docs/DEVELOPMENT_NOTES.md` | working notes written during the challenge |
| `assets/` | README graphics |

</details>

## 📚 Documentation

| | |
|---|---|
| [**User manual**](docs/USER_MANUAL.md) | Run the pipeline from raw files to a submission |
| [**Methodology**](Documentation_template.md) | How the final model was built and tested |
| [**Pipeline README**](business_entity_resolution/README.md) | Every script and file |
| [**Development notes**](docs/DEVELOPMENT_NOTES.md) | Notes written during the challenge |

## 👥 Team

<div align="center">

<table>
<tr>
<td align="center" width="220">
<a href="https://github.com/priyanshusharan-cmd"><img src="https://github.com/priyanshusharan-cmd.png?size=160" width="96" alt="Priyanshu Sharan"/><br/><b>Priyanshu Sharan</b></a><br/>
<sub>Team lead · final pipeline</sub>
</td>
<td align="center" width="220">
<a href="https://github.com/Arsh1255"><img src="https://github.com/Arsh1255.png?size=160" width="96" alt="Abdul Khadar D Jamadar"/><br/><b>Abdul Khadar D Jamadar</b></a><br/>
<sub>Kaggle pipeline · blocking</sub>
</td>
</tr>
</table>

**Team Quantum** · BMS College of Engineering, Bangalore

<sub>Released under the <a href="LICENSE">MIT License</a>. The challenge data belongs to the organizers.</sub>

</div>
