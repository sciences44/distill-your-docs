<h1 align="center">📄 Distill Your Docs — an 8B Teacher, a 0.6B Student, On Your Mac</h1>

<p align="center">
  <strong>Turn a 10-second-per-document enrichment task into a 1.2-second one — and learn what actually transfers.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Apple_Silicon-M1_|_M2_|_M3_|_M4-black?logo=apple&logoColor=white" />
  <img src="https://img.shields.io/badge/MLX-QLoRA_rank_32-blue?logo=apple" />
  <img src="https://img.shields.io/badge/Teachers-2_compared-8A2BE2" />
  <img src="https://img.shields.io/badge/RAM-4.1_GB_peak-orange" />
  <img src="https://img.shields.io/badge/Training-~12_min-1dd1a1" />
  <img src="https://img.shields.io/badge/pkg-uv-blueviolet?logo=astral" />
</p>

<p align="center">
  <code>build corpus → teacher writes → QLoRA → honest evals</code> — all local, one afternoon.
</p>

---

## 📑 Table of Contents

- [💡 The Problem](#-the-problem)
- [❓ The Questions This Repo Answers](#-the-questions-this-repo-answers)
- [🔬 The Experiment](#-the-experiment) — four steps from chance level to 100%
- [📊 The Headline Numbers](#-the-headline-numbers)
- [🧩 Three Findings the Aggregates Hide](#-three-findings-the-aggregates-hide)
- [⚙️ How the Pipeline Works](#%EF%B8%8F-how-the-pipeline-works)
- [🚀 Reproduce It](#-reproduce-it) — up and running in minutes
- [📦 Modules](#-modules) — what each script teaches
- [⚠️ Honest Scope](#%EF%B8%8F-honest-scope)
- [📚 Resources](#-resources)

---

## 💡 The Problem

Every document entering a RAG pipeline needs the same treatment before it reaches the index: a faithful 3-sentence summary plus a handful of categorical facets (what section is it, how company-specific, how numeric, how forward-looking, for whom) that retrieval can filter and rank on.

| Option | Quality | Latency | Catch |
|--------|---------|---------|-------|
| ☁️ Hosted API | High | Fast | Bills per document, forever. Documents leave your machine |
| 🐘 Local 8B model | High (98% faithful) | **10.1 s / document** | The bottleneck of the whole ingestion pipeline |
| **🍎 Distilled 0.6B student** | **Task-level** | **1.24 s / document** | You have to train it — this repo shows how, in ~12 min |

---

## ❓ The Questions This Repo Answers

With runs you can reproduce end to end from a public corpus:

- Can a **0.6B model** learn ONE enrichment task well enough to replace an 8B on it?
- What exactly does distillation **transfer**, and what does it lose?
- Why does **few-shot prompting**, the obvious cheap alternative, fail in a surprising way at this scale?
- Does the **choice of teacher** matter, when both teachers are the same size?

---

## 🔬 The Experiment

One task, held constant: enrich 250 section excerpts from public SEC 10-K annual reports ([EDGAR-CORPUS](https://huggingface.co/datasets/eloukas/edgar-corpus), Apache-2.0) into one JSON object each. Only the model setup changes.

```mermaid
graph LR
    A["🤔 Base 0.6B<br/>can do it?"] -->|"JSON ✓<br/>labels ✗ 36%"| B["📝 Few-shot<br/>fixes it?"]
    B -->|"JSON 43%<br/>contaminated"| C["🔧 Distill from<br/>8B teacher"]
    C -->|"100% sections<br/>faithful 0.73"| D["🔁 Swap the<br/>teacher"]
    D -->|"faithful 0.98<br/>labels collapse"| E["🏆 Teacher choice =<br/>product decision"]

    style A fill:#ff6b6b,color:#fff
    style B fill:#ff9f43,color:#fff
    style C fill:#1dd1a1,color:#fff
    style D fill:#54a0ff,color:#fff
    style E fill:#5f27cd,color:#fff
```

### Step 1️⃣ — Does the base 0.6B already do the job?

Zero-shot, same instructions as the teacher, 49 held-out documents. The surface says almost:

```
Valid JSON:      95.9%   ✓  filing prose is formal, even a small model copies its shape
Faithful:        0.83    ✓  short careful sentences are hard to get wrong
Section label:   36.2%   ✗  chance is 33% — the labels are a coin flip
```

**Parseable is not the same as usable.** For a retrieval index, facets at chance level are worse than no facets: filters silently return the wrong documents.

### Step 2️⃣ — Can few-shot prompting fix it?

The standard cheap fix: put two worked examples in the prompt. At 0.6B it backfired:

| Metric | Zero-shot | Few-shot |
|--------|-----------|----------|
| Valid JSON | 95.9% | 🔻 **42.9%** |
| Faithful | 0.83 | 🔻 **0.29** |
| Latency | 0.74 s | 🔻 2.35 s (re-reads the examples every request) |

The most instructive failure of the whole experiment: **the examples leak into the output**. 14 of the 21 judged few-shot summaries described the *exemplar's* company instead of the target document. A real pair from the runs:

<table>
<tr><th>The document it was given</th><th>The summary it returned</th></tr>
<tr><td>

```text
ITEM 1A. RISK FACTORS
The material risks and
uncertainties that management
believes affect us are described
below... [a regional bank's
risk factors]
```

</td><td>

```text
"PQ Group Holdings Inc. operates
as an integrated global supplier
of specialty catalysts and
chemicals. The company recently
sold two business segments..."
```

</td></tr>
</table>

Observed twice, with two different exemplar pairs — the leak follows the exemplars, word for word. The examples need to move **out of the context window and into the weights**. That is precisely what distillation does.

### Step 3️⃣ — Distill: the teacher writes the textbook

`deepseek-r1:8b` (reasoning) answers the training documents once at temperature 0. Each document + its JSON answer becomes one training example. Then MLX QLoRA (rank 32) on the 4-bit student: **~12 minutes, 4.1 GB peak, on a laptop**.

Two details decide whether you can trust the result:

- **Grade only the answer.** ~88% of each training example is document text. One flag (`--mask-prompt`) masks it out of the loss, so all learning goes into the 450 characters that matter.
- **Never test on a company you trained on.** The split is grouped **by company**, not by document. A naive document split put 45 of 50 test documents on companies seen in training — quietly inflating every score.

| Metric | Base 0.6B | Student | Delta |
|--------|-----------|---------|-------|
| Valid JSON | 95.9% | **100%** | 🟢 +4.1pp |
| Section accuracy (ground truth) | 36.2% | **100%** | 🟢 +63.8pp |
| Numeric density (vs teacher) | 36.2% | **81.6%** | 🟢 +45.4pp |
| Specificity (vs teacher) | 74.5% | **83.7%** | 🟢 +9.2pp |
| Faithful | 0.83 | 🔻 **0.73** | see finding 2 below |
| p50 latency | 0.74 s | 1.24 s | 8x faster than the teacher's 10.1 s |

The student even beats its own teacher on section accuracy (teacher: 95.9% on these 49): trained on 173 of the teacher's answers, it absorbs the dominant pattern and skips the teacher's scattered mistakes.

### Step 4️⃣ — Swap the teacher, keep everything else

Same 0.6B base, same recipe, same corpus. Only the teacher changes: `llama-3.1-8b-instruct`, no reasoning traces, a more careful writing style.

| | Student of the **reasoning** teacher | Student of the **instruct** teacher |
|---|---|---|
| Faithful | 0.73 | 🏆 **0.98** (teacher level, from a model 13x smaller) |
| Composite usable (JSON × faithful) | 0.73 | 🏆 **0.94** |
| Section accuracy (ground truth) | 🏆 **100%** | 68.1% |
| Label diversity | 🏆 healthy | collapsed (audience constant on 250/250) |

The instruct teacher is a **lazy labeler**: one facet constant on every single document, 72.4% ground-truth accuracy itself. The student copied the collapse faithfully — 100% agreement with a constant is not a skill.

> **One student became the perfect classifier. The other became the faithful writer. Neither got both, because neither teacher had both habits.** Picking the teacher is a product decision, not a size decision.

---

## 📊 The Headline Numbers

49 held-out documents, all from companies unseen in training (company-grouped split, zero overlap). Section accuracy is measured against **ground truth** (the section identity is known from sampling) — no teacher, no LLM judge involved. Chance is 33%.

| Arm | Valid JSON | Section accuracy | Faithful | Thesis | p50 latency |
|---|---|---|---|---|---|
| Teacher (8B reasoning) | — (gold) | 98.4% | 0.98 | 1.00 | 10.1 s |
| **Student (0.6B + QLoRA)** | **100%** | **100%** | 0.73 | **1.00** | **1.24 s** |
| Base 0.6B, zero-shot | 95.9% | 36.2% | 0.83 | 1.00 | 0.74 s |
| Base 0.6B, few-shot | 42.9% | 33.3% | 0.29 | 0.48 | 2.35 s |

---

## 🧩 Three Findings the Aggregates Hide

1. **Few-shot contaminates.** At 0.6B, in-context examples don't just guide the model, they leak: 14 of 21 judged few-shot summaries described the *exemplar's* company instead of the target document, most naming it verbatim. Observed twice with two different exemplar pairs — the leak follows the exemplars.
2. **The student trades faithfulness for coverage.** It writes richer, more assertive summaries than the base model and pays for the richness in factual slips (faithful 0.73 vs 0.83). Distillation transfers the teacher's *writing behavior*, not its knowledge.
3. **A second teacher, a different student.** The same 0.6B base distilled from llama-3.1-8b-instruct reaches **0.98 faithful** (composite usable rate 0.94) — but that teacher is a *lazy labeler*, and the student copies the collapse. **Audit the teacher's own habits on your labels before you spend the training run: the student will copy the habits, not the intent.**

---

## ⚙️ How the Pipeline Works

```
public HF dataset ──> build_corpus.py ──> 250 filing sections (local)
                        │
                        v
              gen_teacher.py (8B, temp 0)          the teacher writes the training data
                        │
                        v
              prepare_data.py                      chat JSONL, response-only loss,
                        │                          split GROUPED BY COMPANY (no leakage)
                        v
              train.sh (MLX QLoRA, rank 32)        ~12 min on Apple Silicon, 4.1 GB peak
                        │
                        v
              evaluate.py + judge pass             schema, ground-truth accuracy, labels,
                                                   latency, 4 binary summary checks
                                                   + negative control (0/15)
```

Two protocol choices worth a word:

- **The judge is itself an LLM**, which should make you suspicious by default. The negative control answers the suspicion: 15 deliberately mismatched pairs (real document, summary of a different document) → **0 of 15 rated faithful**.
- **Teacher-as-gold rewards imitating a broken teacher** (the lazy-labeler finding shows exactly this). Where an objective anchor exists — the section identity, known from sampling — the eval uses it.

---

## 🚀 Reproduce It

```bash
# 0. Requirements: Apple Silicon Mac, uv, ollama
uv sync
ollama pull deepseek-r1:8b        # reasoning teacher
ollama pull llama3.1:8b           # instruct teacher (control arm)

# 1. Build the corpus (streams the public dataset, ~2 min, nothing to request)
python3 scripts/build_corpus.py 250

# 2-6. Full pipeline: both teachers, both students, all evaluations
bash scripts/run_all.sh
```

Everything runs locally. The corpus is built from a public, permissively licensed dataset, so the whole experiment is reproducible without any private data. Point `build_corpus.py` at your own documents and you can have a student model of your own by tonight.

---

## 📦 Modules

| Step | Script | What you learn |
|---|---|---|
| 1️⃣ | `scripts/build_corpus.py` | Stream a public HF dataset into a balanced local corpus (sections, cleaning, capping) |
| 2️⃣ | `scripts/gen_teacher.py` | Teacher generation at temperature 0; parsing reasoning-model output |
| 3️⃣ | `scripts/prepare_data.py` | Teacher outputs → MLX chat JSONL: response-only loss masking + a company-grouped split (the anti-leakage step most tutorials skip) |
| 4️⃣ | `scripts/train.sh` | QLoRA on a 4-bit 0.6B with MLX: rank, masking, seeds, memory footprint |
| 5️⃣ | `scripts/evaluate.py` | Arm-by-arm evaluation: schema validity, ground-truth accuracy, label agreement, latency percentiles |
| 6️⃣ | judge pass + `scripts/aggregate_scorecard.py` | Reference-free summary judging: 4 binary checks + a mismatched-pair negative control |

---

## ⚠️ Honest Scope

- One task family (summary + 5 facets on SEC filing sections), one student (Qwen3-0.6B-4bit), ~175 training examples, a 49-document test set, a single seed.
- One document genre: formal filing prose. The base model's decent zero-shot summaries may not survive noisier corpora.
- Label agreement is measured against the teacher's own outputs (teacher-as-gold), which favors imitation — that is exactly why the ground-truth section check is in the table, and why the lazy-labeler finding matters.
- The judge is a single frontier model with a negative control (mismatched pairs collapse to 0/15 faithful), not a judge panel.
- Latencies are wall-clock on one machine (Apple Silicon, MLX / ollama); they will differ on yours.

---

## 📚 Resources

- 📖 **The full write-up**: [Distill Your Docs: an 8B Teacher, a 0.6B Student, and What Actually Transfers](https://sciences44.com/blog/distill-your-docs-8b-teacher-06b-student-on-your-mac/) — every number in the article comes from these scripts
- 🧪 Sibling repo: [mlx-lora-finetune](https://github.com/sciences44/mlx-lora-finetune) — same MLX training stack, applied to Text-to-SQL
- 📦 Dataset: [EDGAR-CORPUS](https://huggingface.co/datasets/eloukas/edgar-corpus) (Apache-2.0)

## License

Apache 2.0
