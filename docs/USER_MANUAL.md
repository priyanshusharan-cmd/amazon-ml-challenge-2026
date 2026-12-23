<div align="center">

<img src="../assets/hero.svg" alt="Amazon ML Challenge 2026" width="100%"/>

# Business entity resolution user manual

Run the pipeline from raw files to a submission, and know what each stage does.

[Back to the README](../README.md) · [Problem](../PROBLEM_STATEMENT.md) · [Methodology](../Documentation_template.md) · [Pipeline details](../business_entity_resolution/README.md) · [Development notes](DEVELOPMENT_NOTES.md)

</div>

## Contents

1. [What it does](#1-what-it-does)
2. [What you need](#2-what-you-need)
3. [Get the code and the data](#3-get-the-code-and-the-data)
4. [Install](#4-install)
5. [Run everything](#5-run-everything)
6. [What each stage does](#6-what-each-stage-does)
7. [Stopping and resuming](#7-stopping-and-resuming)
8. [The output files](#8-the-output-files)
9. [Validate and package](#9-validate-and-package)
10. [Measuring a change](#10-measuring-a-change)
11. [The threshold](#11-the-threshold)
12. [France](#12-france)
13. [Settings](#13-settings)
14. [Using it on other business lists](#14-using-it-on-other-business-lists)
15. [Troubleshooting](#15-troubleshooting)
16. [Lessons that cost us points](#16-lessons-that-cost-us-points)
17. [Glossary](#17-glossary)
18. [Questions and answers](#18-questions-and-answers)

---

## 1. What it does

Three lists describe businesses. The same shop appears as `SHARMA TRADERS PVT LTD`, `sharmatraders.com` and in Tamil
script. For every business in list 1, the pipeline finds its records in lists 2 and 3, and avoids look-alikes.

A wrong match costs twice as much as a missed one, so it is careful by design.

## 2. What you need

| | |
|---|---|
| Python | 3.10 |
| Memory | 16 GB |
| Disk | About 4.5 GB for the data, plus room for what every stage stores |
| GPU | An NVIDIA card is strongly recommended. We used an RTX 4050 with 6 GB. |
| Time | 4 to 5 hours for a full run |

## 3. Get the code and the data

The data is stored with Git LFS.

```bash
git lfs install
git clone https://github.com/priyanshusharan-cmd/amazon-ml-challenge-2026.git
```

Only want to read the code? Skip the large files:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/priyanshusharan-cmd/amazon-ml-challenge-2026.git
```

Run `git lfs pull` inside the folder when you need them. The challenge data belongs to the organisers.

## 4. Install

```bash
cd amazon-ml-challenge-2026
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r business_entity_resolution/requirements.txt
```

Check the GPU:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

## 5. Run everything

```bash
cd business_entity_resolution/src
python prepare_data.py
python build_normalized.py train test
python candidates.py train test
python build_features.py train test
cd v2
python run_v2.py 0.7
```

`0.7` is the confidence needed for a match. The result lands in `cache/runs/`. Copy both `.tsv` files into `output/`.

## 6. What each stage does

| Stage | Does | Why |
|---|---|---|
| `prepare_data.py` | Turns text files into Parquet | Everything after it loads faster |
| `build_normalized.py` | Cleans names and addresses | `Pvt Ltd`, accents, scripts and typos hide matches |
| `candidates.py` | Finds the 10 most similar businesses for each record | Comparing everything with everything is impossible |
| `build_features.py` | Measures each pair | The model needs numbers |
| `run_v2.py` | Trains two models and writes the result | The first scores pairs. The second compares one record's candidates with each other. |

If a true match isn't among the 10 candidates, no model can find it. That's why recall there matters most. It is 98.7%.

## 7. Stopping and resuming

Press `Ctrl+C` whenever you need the computer. Run the same command later, and finished parts are skipped.

A watchdog stops a stage before memory runs out. Close other programs and start again. To redo a stage from the
beginning, delete its folder in `cache/runs/`.

## 8. The output files

| File | Contents |
|---|---|
| `output/matching_results.tsv` | One line per business in list 1 with its matches. Empty means none. |
| `output/candidate_pairs.tsv` | All pairs that were considered |

Every match also has to appear among the candidates.

## 9. Validate and package

From the main folder:

```bash
python utils/validate_submission.py \
  --matching output/matching_results.tsv \
  --candidate output/candidate_pairs.tsv \
  --test-dir student_resource/dataset/test
python make_submission.py Quantum
```

The validator needs about 10 GB of memory, so run it alone.

## 10. Measuring a change

| Part of the data | Use it |
|---|---|
| TRAIN | To train |
| DEV | To compare ideas, as often as you like |
| CONF | **Once**, at the very end. The script refuses a second time. |

```bash
cd business_entity_resolution/src/v2
python eval_v2.py
```

It prints the score, a sweep over thresholds, and results by country. `stress_build.py` and `stress_eval.py` test the
hardest case: the same name at another address.

## 11. The threshold

| Value | Effect |
|---|---|
| Higher, 0.80 | Fewer matches, more of them right |
| **0.70** | Our choice |
| Lower, 0.60 | More matches, more mistakes |

Between 0.65 and 0.80 the score barely changes. A model that only works at one exact value isn't reliable.

## 12. France

France appears only in the test data, without any labelled examples. The scripts in `src/v4/` clean French names with
French rules and score them again. The results for the US and India stay as they are. The commands are in the
[pipeline README](../business_entity_resolution/README.md).

## 13. Settings

| Variable | Meaning |
|---|---|
| `ER_DATA_DIR` | Where the challenge data is |
| `ER_CACHE_DIR` | Where stages store their work. Choose a fast disk with space. |
| `ER_OUTPUT_DIR` | Where results go |

## 14. Using it on other business lists

1. Give your lists the same columns as the challenge files. See the [problem statement](../PROBLEM_STATEMENT.md).
2. Start with a few thousand rows.
3. Reuse the cleaning and the search for candidates as they are.
4. Label a few hundred pairs yourself. Without labels you can't know whether it works.
5. Choose the threshold for your own costs. Is a wrong match worse, or a missed one?

Business lists can contain personal data, such as a sole trader's home address. Check that you may process them.

## 15. Troubleshooting

| You see | Do this |
|---|---|
| Data files of about 130 bytes | They are LFS pointers. Run `git lfs pull`. |
| `torch.cuda.is_available()` is `False` | Install the CUDA build, and update the graphics driver |
| CUDA out of memory | Close other programs that use the GPU |
| A stage stops because of memory | The watchdog did its job. Close programs and run it again. |
| "refuses to run twice" | The confirmation part was used. That's on purpose. |
| The validator is killed | Free 10 GB of memory |
| A Windows path problem | Clone into a short path such as `C:\er` |

## 16. Lessons that cost us points

- A model that looked at *other* records scored 0.987 locally and 0.933 on the leaderboard. We withdrew it.
- The biggest gains in the final model came from direct evidence about the pair itself, more training data, and
  a second stage. The README's ablation table shows each step.
- Our second version reached 0.895 locally with embeddings. The third, built on characters and addresses, reached 0.983.
- Keep one part of the data sealed. Ours gave 0.98321, almost exactly what development had promised.

## 17. Glossary

| Term | Meaning |
|---|---|
| **Blocking** | Choosing which pairs are worth comparing |
| **Candidate** | A possible match |
| **Entity resolution** | Finding records that mean the same real thing |
| **F0.5** | A score in which precision counts more than recall |
| **LightGBM** | A fast model made of decision trees |
| **LFS** | Git's way of storing large files |
| **Transliteration** | Writing the sounds of one script in another |

## 18. Questions and answers

**Can I run it without a GPU?** Yes. Finding candidates takes much longer.

**Which version should I read?** `src/v2/`. The older files stay for reference.

**Is the data free to use?** It belongs to the organisers. Our code is MIT.

**Who made it?** Team Quantum: Priyanshu Sharan and Abdul Khadar D Jamadar.
