# 🧠 Adaptive Diagnostic Engine

> **Production-grade Computerised Adaptive Testing** using 3-Parameter Logistic IRT,
> Bayesian EAP Estimation, Maximum Fisher Information item selection, and Anthropic Claude
> for personalised learning plans.

[![CI](https://github.com/your-username/adaptive-diagnostic-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/your-username/adaptive-diagnostic-engine/actions)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green.svg)](https://fastapi.tiangolo.com)
[![MongoDB](https://img.shields.io/badge/MongoDB-7.0-brightgreen.svg)](https://mongodb.com)

---

## Table of Contents

1. [Architecture](#architecture)
2. [Quick Start](#quick-start)
3. [IRT Algorithm — Deep Dive](#irt-algorithm--deep-dive)
4. [API Reference](#api-reference)
5. [MongoDB Schema](#mongodb-schema)
6. [Testing](#testing)
7. [AI Log](#ai-log)

---

## Architecture

```
adaptive-diagnostic-engine/
├── app/
│   ├── core/
│   │   ├── config.py           ← Pydantic Settings — single source of truth
│   │   ├── database.py         ← Motor async client + index creation on startup
│   │   └── logging.py          ← Loguru: JSON prod / coloured dev
│   ├── models/
│   │   └── schemas.py          ← Pydantic v2 schemas (DB docs + API DTOs)
│   ├── routes/
│   │   ├── sessions.py         ← Adaptive test loop endpoints
│   │   └── questions.py        ← Question bank seeding + admin
│   ├── services/
│   │   ├── irt/
│   │   │   ├── models.py       ← 3PL P(θ), Fisher Information, conversions
│   │   │   ├── estimators.py   ← EAP (Gaussian quadrature) + MLE (Newton-Raphson)
│   │   │   ├── selector.py     ← CC-MFI + Sympson-Hetter exposure control
│   │   │   └── stopping.py     ← Multi-criteria stopping rules
│   │   ├── question_service.py ← DB queries + MFI selection orchestration
│   │   ├── session_service.py  ← Session lifecycle + ability update loop
│   │   └── ai_insights.py      ← Async Anthropic Claude integration
│   └── main.py                 ← FastAPI app, lifespan, middleware
├── tests/
│   ├── unit/                   ← 30+ unit tests, zero external dependencies
│   └── integration/            ← End-to-end API tests with real MongoDB
├── .github/workflows/ci.yml    ← CI: lint → unit tests → integration → docker build
├── docker-compose.yml          ← One-command: MongoDB + API
├── Dockerfile                  ← Multi-stage, non-root user, healthcheck
└── README.md
```

### Key Design Decisions

| Decision | Alternative | Why this choice |
|---|---|---|
| **EAP → MLE hybrid** | MLE only | MLE is undefined for all-correct/all-wrong starts; EAP is stable always |
| **3PL over 1PL** | Rasch model | 4-option MC items have ~25% guessing; ignoring it biases θ upward |
| **CC-MFI** | Random selection | MFI maximises measurement precision; content balancing ensures blueprint coverage |
| **Newton-Raphson MLE** | Bisection | O(log n) convergence; uses second-order information |
| **Motor async** | PyMongo sync | FastAPI is async; sync DB calls block the event loop |
| **Loguru** | stdlib logging | Structured JSON output, level=TRACE, no boilerplate |
| **Pydantic v2** | dataclasses | Automatic validation, serialisation, and OpenAPI schema generation |

---

## Quick Start

### Option A — Docker Compose (Recommended)

```bash
git clone https://github.com/your-username/adaptive-diagnostic-engine.git
cd adaptive-diagnostic-engine

# Add your Anthropic key (optional — fallback plan works without it)
echo "ANTHROPIC_API_KEY=sk-ant-..." > .env

docker compose up --build
```

The API is live at **http://localhost:8000/docs**

### Option B — Local Python

```bash
# 1. Prerequisites: Python 3.12, MongoDB 6+ running locally

git clone https://github.com/your-username/adaptive-diagnostic-engine.git
cd adaptive-diagnostic-engine

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env    # Edit ANTHROPIC_API_KEY

uvicorn app.main:app --reload
```

### Seed + Play (Both Options)

```bash
# Seed the 30-item calibrated question bank
curl -X POST http://localhost:8000/api/v1/questions/seed

# Start a session
curl -X POST http://localhost:8000/api/v1/sessions \
  -H "Content-Type: application/json" \
  -d '{"student_name": "Alice"}'
# → {"session_id": "abc123", ...}

# Get the first IRT-optimal question
curl http://localhost:8000/api/v1/sessions/abc123/next-question

# Submit an answer
curl -X POST http://localhost:8000/api/v1/sessions/submit-answer \
  -H "Content-Type: application/json" \
  -d '{"session_id": "abc123", "question_id": "...", "selected_answer": "B"}'

# Repeat until session_complete == true, then:
curl -X POST http://localhost:8000/api/v1/sessions/abc123/generate-plan
```

---

## IRT Algorithm — Deep Dive

### Model: 3-Parameter Logistic (3PL)

```
P(correct | θ, a, b, c) = c + (1 - c) · σ(Da(θ - b))
```

| Parameter | Symbol | Meaning | Typical Range |
|---|---|---|---|
| Ability | θ (theta) | Student latent trait | −4 to +4 |
| Discrimination | a | Slope at the inflection point | 0.5–2.5 |
| Difficulty | b | Ability where P = (c+1)/2 | −3 to +3 |
| Guessing | c | Lower asymptote (chance level) | 0.20–0.25 for 4-option MC |
| Scaling | D | Maps logistic → normal-ogive | 1.702 |

The guessing parameter `c = 0.25` is critical for GRE-style multiple choice. Without it, a student answering randomly would appear to have θ ≈ −1.4 instead of the correct 0.0 — a substantial bias.

### Ability Estimation

#### Phase 1 (n < 5 items): EAP — Expected A Posteriori

Bayesian estimation via Gaussian quadrature over a 61-point grid:

```
π(θ | u) ∝ L(u | θ) · g(θ)
         = Π_i P_i(θ)^u_i [1−P_i(θ)]^(1−u_i) · N(0, 1)

θ̂_EAP = ∫ θ · π(θ|u) dθ / ∫ π(θ|u) dθ

SE_EAP = √[ ∫ θ² π(θ|u) dθ / ∫ π(θ|u) dθ  −  θ̂²_EAP ]
```

**Why EAP for small n?** MLE requires at least one correct and one incorrect response to be defined. EAP works from item 1 and naturally shrinks extreme estimates toward the population mean via the prior.

#### Phase 2 (n ≥ 5 items): MLE refinement via Newton-Raphson

Starting from the EAP estimate, we maximise the log-likelihood:

```
∂ℓ/∂θ  = Σ_i  aᵢD · (uᵢ − Pᵢ)(Pᵢ − cᵢ) / [Pᵢ(1 − cᵢ)]

∂²ℓ/∂θ² = −Σ_i  I_i(θ)    (negative test information)

θ_{t+1} = θ_t − [∂ℓ/∂θ] / [∂²ℓ/∂θ²]
```

Converges in typically 3–7 iterations (tolerance = 1e-5). Clamped to [−4.5, 4.5].

### Standard Error of Measurement

```
I_test(θ) = Σ_i  (Daᵢ)² · (Pᵢ − cᵢ)² · (1 − Pᵢ)
             ────────────────────────────────────────
                     Pᵢ · (1 − cᵢ)²

SE(θ) = 1 / √I_test(θ̂)
```

SE is the primary stopping criterion. The test stops when SE < 0.30 (approximately ±0.59 score points at 95% confidence), a standard threshold in operational CAT programs.

### Item Selection: Content-Constrained MFI

Pure Maximum Fisher Information selects the item maximising `I_i(θ̂)`:

```
i* = argmax_{i ∉ S}  I_i(θ̂)
```

We add two constraints:

**1. Content Balancing** — ensure topic blueprint is met:
```
Deficit_k = target_proportion_k − observed_proportion_k

If max_k(Deficit_k) > 0.15:
    restrict pool to topic k*  →  then run MFI within that pool
```

**2. Sympson-Hetter Exposure Control** — prevent item over-exposure:
```
For each candidate item i:
    r_i = exposure_count_i / total_administrations
    K_i = min(r_target / r_i, 1.0)           # exposure weight

Item i included in pool only if U(0,1) < K_i
```
This ensures no item appears in more than 40% of test administrations — important for test security.

### Multi-Criteria Stopping Rules

The test terminates when the first of these conditions is met (after ≥ 5 items):

| Rule | Condition | Rationale |
|---|---|---|
| Max items | n ≥ 10 | Hard ceiling |
| SE precision | SE(θ) < 0.30 | Sufficient measurement accuracy |
| Ability stability | max\|Δθ\| < 0.05 over last 3 items | θ has converged |

---

## API Reference

### Sessions

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1/sessions` | Start a new CAT session |
| `GET` | `/api/v1/sessions/{id}/next-question` | Fetch next CC-MFI selected question |
| `POST` | `/api/v1/sessions/submit-answer` | Submit answer; triggers EAP/MLE update |
| `GET` | `/api/v1/sessions/{id}/summary` | Full summary: θ, SE, topic breakdown, trajectory |
| `POST` | `/api/v1/sessions/{id}/generate-plan` | Generate AI study plan (session must be complete) |

### Questions

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1/questions/seed` | Seed 30-item calibrated question bank (idempotent) |
| `GET` | `/api/v1/questions?topic=Algebra` | List questions (admin; correct_answers redacted) |

### Operations

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Liveness probe |
| `GET` | `/readiness` | Readiness probe (checks DB connectivity) |

---

## MongoDB Schema

### `questions` collection

```javascript
{
  _id: ObjectId,
  text: String,
  options: { A: String, B: String, C: String, D: String },
  correct_answer: "A"|"B"|"C"|"D",
  explanation: String,
  topic: "Algebra"|"Geometry"|"Arithmetic"|"Data Analysis"|"Vocabulary"|"Reading Comprehension"|"Critical Reasoning",
  tags: [String],

  // Calibrated 3PL IRT parameters
  difficulty:  Number,  // Normalised [0.1, 1.0]
  irt_a:       Number,  // Discrimination [0.8, 1.8]
  irt_b:       Number,  // Difficulty logit scale
  irt_c:       Number,  // Guessing [0.20, 0.25]

  // Exposure tracking (updated atomically on each administration)
  exposure_count:        Number,
  total_administrations: Number,
  created_at: ISODate
}
// Indexes: (difficulty, topic), topic, irt_b, exposure_count
```

### `user_sessions` collection

```javascript
{
  _id: ObjectId,
  student_name: String,

  // Adaptive state (updated after every response)
  theta:            Number,   // Current ability estimate
  theta_se:         Number,   // Standard error of measurement
  theta_history:    [Number], // θ after each item
  test_information: Number,   // Accumulated Fisher information

  // Content tracking
  topic_counts: { Algebra: 2, Vocabulary: 1, ... },

  // Session progress
  questions_answered: Number,
  responses: [{
    question_id:       String,
    topic:             String,
    difficulty:        Number,
    irt_a: irt_b: irt_c: Number,
    is_correct:        Boolean,
    theta_before:      Number,
    theta_after:       Number,
    se_after:          Number,
    info_contributed:  Number,
    estimation_method: "EAP"|"MLE",
    answered_at:       ISODate
  }],

  stop_reason:   String|null,  // "max_items_reached"|"se_threshold_0.28"|"ability_stable_delta_0.03"
  is_complete:   Boolean,
  study_plan:    String|null,
  started_at:    ISODate,
  completed_at:  ISODate|null
}
// Indexes: student_name, is_complete, started_at (desc)
```

---

## Testing

```bash
# Install dev dependencies
pip install -r requirements-dev.txt

# Unit tests (no MongoDB required)
pytest tests/unit/ -v --cov=app --cov-report=term-missing

# Integration tests (requires MongoDB)
MONGODB_URL=mongodb://localhost:27017 pytest tests/integration/ -v

# Full suite
pytest -v
```

The unit test suite validates:
- 3PL probability function (monotonicity, boundary conditions, discrimination effects)
- Fisher Information (non-negativity, peak near b, guessing's effect)
- EAP estimator (prior mean at n=0, shrinkage, SE convergence)
- Difficulty ↔ IRT b bidirectional conversion
- Stopping criteria (all three rules independently)
- MFI item selection (highest-information item wins, answered items excluded)

---

## AI Log

### How AI tools accelerated development

**Architecture scaffolding (~45% time saved)**
Used Claude to generate the initial FastAPI lifespan handler, Motor connection boilerplate, Pydantic v2 model stubs, and router wiring. This let me focus immediately on the mathematically non-trivial parts.

**IRT formula cross-checking**
After implementing 3PL from memory using Baker & Kim (2004) "Item Response Theory", I used Claude to cross-verify the 3PL score equation's first and second derivatives. The Fisher information formula for 3PL (with the `(P−c)²` numerator) is easy to misremember — AI caught a sign error in my second derivative.

**Prompt engineering for study plan**
Iteratively refined the study plan system prompt with Claude until it reliably produced the STEP 1/2/3 structured output with measurable goals. Key insight: including raw psychometric data (θ, SE, per-topic accuracy with percentages) produces dramatically more specific advice than high-level summaries.

**Unit test skeleton**
Generated the test class structure and basic assertions with AI; edge cases (guessing lower asymptote approaching c, EAP posterior shrinkage from extreme values, content balancing deficit threshold) were designed manually after reading CAT literature.

### Where AI fell short

**EAP numerical stability at extremes**
The first AI-generated EAP implementation used raw probabilities instead of log-space arithmetic. With 10 items, `Π P_i(θ)` underflows to 0.0 for θ far from the responses, making the posterior all-zeros. Had to switch to `log_posterior` and the log-sum-exp trick manually — AI suggested it when prompted but didn't proactively include it.

**Motor + Pydantic v2 integration**
AI consistently suggested `model.dict(by_alias=True)` (Pydantic v1 API). Spent 20 minutes debugging a `AttributeError: 'QuestionDB' object has no attribute 'dict'` before manually correcting to `model.model_dump(by_alias=True)`.

**3PL vs 1PL stopping SE threshold**
AI confidently suggested SE < 0.30 as a "standard threshold." When asked for a citation, it hedged. The actual calibration is test-dependent; I verified 0.30 as appropriate for our 10-item, high-discrimination bank using information-based analysis of the item pool.

**Sympson-Hetter exposure control**
AI had a conceptual understanding of item exposure control but produced incorrect `K_i` update logic. The probabilistic inclusion rule required reading the original Sympson & Hetter (1985) paper and implementing from scratch.

---

## Future Improvements

| Feature | Description | Complexity |
|---|---|---|
| **Multidimensional IRT (MIRT)** | Model correlated skills (Algebra ↔ Data Analysis) | High |
| **Bayesian MAP estimator** | Alternative to MLE for small n with strong prior | Medium |
| **Progressive web app** | React frontend with real-time θ trajectory chart | Medium |
| **Item calibration pipeline** | Estimate a/b/c from real student response data | High |
| **D-optimal item selection** | Maximise information for confidence intervals, not just point estimates | Medium |
| **Session resumption** | Allow students to continue interrupted sessions | Low |
| **Prometheus metrics** | Expose test_information, avg_se, session_count metrics | Low |
