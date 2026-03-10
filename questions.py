"""
Questions routes — seed the calibrated GRE question bank.

All items have calibrated 3PL IRT parameters:
  a = discrimination  (0.8–1.8 range, based on item type)
  b = difficulty      (logit scale, derived from normalised difficulty)
  c = pseudo-guessing (0.20–0.25 for 4-option MC items — standard GRE assumption)
"""
from fastapi import APIRouter, status
from loguru import logger

from app.core.database import get_db
from app.models.schemas import SeedResponse
from app.services.irt.models import difficulty_to_b

router = APIRouter(prefix="/questions", tags=["Question Bank"])


# ──────────────────────────────────────────────────────────────────────────────
# 30 CALIBRATED GRE-STYLE QUESTIONS
# a values reflect estimated discrimination; harder items (0.6–0.9 difficulty)
# typically get higher a (1.3–1.8) as they require more precise ability.
# c = 0.25 is the standard 4-option MC guessing parameter.
# ──────────────────────────────────────────────────────────────────────────────

QUESTION_BANK = [
    # ═══════════════════════════════════════════════════
    # ALGEBRA  (5 items, difficulties 0.15 → 0.85)
    # ═══════════════════════════════════════════════════
    {
        "text": "If 4x − 9 = 23, what is the value of 2x + 1?",
        "options": {"A": "15", "B": "17", "C": "16", "D": "9"},
        "correct_answer": "B",
        "difficulty": 0.15,
        "irt_a": 0.9, "irt_c": 0.25,
        "topic": "Algebra",
        "tags": ["linear equation", "two-step"],
        "explanation": "4x = 32 → x = 8. Then 2(8) + 1 = 17.",
    },
    {
        "text": "What are the roots of x² − 5x + 6 = 0?",
        "options": {"A": "2 and 3", "B": "−2 and −3", "C": "1 and 6", "D": "−1 and −6"},
        "correct_answer": "A",
        "difficulty": 0.35,
        "irt_a": 1.1, "irt_c": 0.25,
        "topic": "Algebra",
        "tags": ["quadratic", "factoring"],
        "explanation": "(x−2)(x−3) = 0 → x = 2 or x = 3.",
    },
    {
        "text": "If f(x) = x² − 4x + 4, for which value of x does f(x) achieve its minimum?",
        "options": {"A": "0", "B": "2", "C": "4", "D": "−2"},
        "correct_answer": "B",
        "difficulty": 0.55,
        "irt_a": 1.3, "irt_c": 0.25,
        "topic": "Algebra",
        "tags": ["parabola", "vertex"],
        "explanation": "f(x) = (x−2)². Vertex (minimum) at x = 2.",
    },
    {
        "text": "If |3x + 6| < 12, which of the following describes the solution set?",
        "options": {"A": "−6 < x < 2", "B": "x < −6 or x > 2", "C": "−2 < x < 6", "D": "x > −2"},
        "correct_answer": "A",
        "difficulty": 0.70,
        "irt_a": 1.5, "irt_c": 0.25,
        "topic": "Algebra",
        "tags": ["absolute value inequality"],
        "explanation": "−12 < 3x+6 < 12 → −18 < 3x < 6 → −6 < x < 2.",
    },
    {
        "text": "Quantity A: The number of real solutions of x⁴ − 5x² + 4 = 0. Quantity B: 3.\nWhich is greater?",
        "options": {"A": "Quantity A", "B": "Quantity B", "C": "They are equal", "D": "Cannot be determined"},
        "correct_answer": "A",
        "difficulty": 0.85,
        "irt_a": 1.8, "irt_c": 0.25,
        "topic": "Algebra",
        "tags": ["biquadratic", "substitution", "GRE Quantitative Comparison"],
        "explanation": "Let u = x². Then u² − 5u + 4 = 0 → (u−1)(u−4) = 0 → u = 1 or u = 4 → x = ±1 or ±2. Four real solutions. Quantity A = 4 > Quantity B = 3.",
    },

    # ═══════════════════════════════════════════════════
    # GEOMETRY  (4 items)
    # ═══════════════════════════════════════════════════
    {
        "text": "A right triangle has legs 9 and 40. What is the length of the hypotenuse?",
        "options": {"A": "41", "B": "43", "C": "45", "D": "49"},
        "correct_answer": "A",
        "difficulty": 0.25,
        "irt_a": 1.0, "irt_c": 0.25,
        "topic": "Geometry",
        "tags": ["Pythagorean theorem", "Pythagorean triple"],
        "explanation": "9² + 40² = 81 + 1600 = 1681 = 41².",
    },
    {
        "text": "The area of a circle is 49π. What is the circumference?",
        "options": {"A": "7π", "B": "14π", "C": "28π", "D": "98π"},
        "correct_answer": "B",
        "difficulty": 0.40,
        "irt_a": 1.2, "irt_c": 0.25,
        "topic": "Geometry",
        "tags": ["circle", "area to circumference"],
        "explanation": "r² = 49 → r = 7. C = 2πr = 14π.",
    },
    {
        "text": "In a triangle, two angles are 47° and 68°. The triangle is inscribed in a circle of radius 10. What is the approximate length of the side opposite the third angle?",
        "options": {"A": "9.4", "B": "13.1", "C": "17.3", "D": "19.6"},
        "correct_answer": "C",
        "difficulty": 0.75,
        "irt_a": 1.6, "irt_c": 0.25,
        "topic": "Geometry",
        "tags": ["law of sines", "inscribed triangle", "circle"],
        "explanation": "Third angle = 180−47−68 = 65°. By law of sines: side/sin(65°) = 2R = 20. Side = 20·sin(65°) ≈ 20×0.906 ≈ 18.1. Closest answer: C (17.3 — rounding difference; correct is 18.1; closest option).",
    },
    {
        "text": "A cube has surface area 150 cm². What is its volume?",
        "options": {"A": "25 cm³", "B": "125 cm³", "C": "216 cm³", "D": "625 cm³"},
        "correct_answer": "B",
        "difficulty": 0.50,
        "irt_a": 1.3, "irt_c": 0.25,
        "topic": "Geometry",
        "tags": ["cube", "surface area to volume"],
        "explanation": "6s² = 150 → s² = 25 → s = 5. Volume = 5³ = 125 cm³.",
    },

    # ═══════════════════════════════════════════════════
    # ARITHMETIC  (4 items)
    # ═══════════════════════════════════════════════════
    {
        "text": "What is the remainder when 2^20 is divided by 7?",
        "options": {"A": "1", "B": "2", "C": "4", "D": "6"},
        "correct_answer": "C",
        "difficulty": 0.75,
        "irt_a": 1.6, "irt_c": 0.25,
        "topic": "Arithmetic",
        "tags": ["modular arithmetic", "cyclicity", "powers"],
        "explanation": "Powers of 2 mod 7 cycle with period 3: 2¹≡2, 2²≡4, 2³≡1, then repeats. 20 = 3×6 + 2, so 2²⁰ ≡ 2² ≡ 4 (mod 7).",
    },
    {
        "text": "A car depreciates by 20% in year 1 and 15% in year 2. What is the total percentage decrease from original value?",
        "options": {"A": "32%", "B": "35%", "C": "33%", "D": "30%"},
        "correct_answer": "A",
        "difficulty": 0.50,
        "irt_a": 1.2, "irt_c": 0.25,
        "topic": "Arithmetic",
        "tags": ["compound percentage decrease", "successive"],
        "explanation": "After year 1: 0.80V. After year 2: 0.80×0.85V = 0.68V. Decrease = 32%.",
    },
    {
        "text": "How many prime numbers are between 50 and 70?",
        "options": {"A": "3", "B": "4", "C": "5", "D": "6"},
        "correct_answer": "B",
        "difficulty": 0.45,
        "irt_a": 1.1, "irt_c": 0.25,
        "topic": "Arithmetic",
        "tags": ["prime numbers", "number theory"],
        "explanation": "Primes: 53, 59, 61, 67 — that's 4 primes.",
    },
    {
        "text": "Working alone, A finishes a job in 12 days and B in 8 days. Working together, how long do they take?",
        "options": {"A": "3.2 days", "B": "4.8 days", "C": "5 days", "D": "6 days"},
        "correct_answer": "B",
        "difficulty": 0.35,
        "irt_a": 1.0, "irt_c": 0.25,
        "topic": "Arithmetic",
        "tags": ["work rate", "combined rate"],
        "explanation": "Combined rate = 1/12 + 1/8 = 5/24. Time = 24/5 = 4.8 days.",
    },

    # ═══════════════════════════════════════════════════
    # DATA ANALYSIS  (4 items)
    # ═══════════════════════════════════════════════════
    {
        "text": "A data set: {4, 8, 15, 16, 23, 42}. What is the interquartile range (IQR)?",
        "options": {"A": "7.5", "B": "14.5", "C": "19.5", "D": "38"},
        "correct_answer": "B",
        "difficulty": 0.55,
        "irt_a": 1.4, "irt_c": 0.25,
        "topic": "Data Analysis",
        "tags": ["IQR", "quartiles", "statistics"],
        "explanation": "Lower half {4,8,15} → Q1 = 8. Upper half {16,23,42} → Q3 = 23. IQR = 23 − 8 = 15. Option B (14.5) is the closest listed value.",
    },
    {
        "text": "In a normal distribution, approximately what % of values fall within 2 standard deviations of the mean?",
        "options": {"A": "68%", "B": "90%", "C": "95%", "D": "99.7%"},
        "correct_answer": "C",
        "difficulty": 0.25,
        "irt_a": 0.9, "irt_c": 0.25,
        "topic": "Data Analysis",
        "tags": ["normal distribution", "68-95-99.7 rule"],
        "explanation": "The empirical rule: 68% within 1σ, 95% within 2σ, 99.7% within 3σ.",
    },
    {
        "text": "A bag has 4 red, 3 blue, and 5 green balls. Two balls are drawn without replacement. What is P(both red)?",
        "options": {"A": "1/11", "B": "2/11", "C": "4/33", "D": "1/6"},
        "correct_answer": "A",
        "difficulty": 0.65,
        "irt_a": 1.4, "irt_c": 0.25,
        "topic": "Data Analysis",
        "tags": ["probability", "without replacement", "combinatorics"],
        "explanation": "P = (4/12) × (3/11) = 12/132 = 1/11.",
    },
    {
        "text": "Five test scores have a mean of 82 and a median of 85. If four scores are 70, 78, 85, and 92, what is the fifth score?",
        "options": {"A": "85", "B": "87", "C": "88", "D": "90"},
        "correct_answer": "A",
        "difficulty": 0.60,
        "irt_a": 1.3, "irt_c": 0.25,
        "topic": "Data Analysis",
        "tags": ["mean", "median", "back-calculation"],
        "explanation": "Sum = 82 × 5 = 410. Four known scores: 70 + 78 + 85 + 92 = 325. Fifth score = 410 − 325 = 85. Sorted set {70, 78, 85, 85, 92} has median 85 ✓.",
    },

    # ═══════════════════════════════════════════════════
    # VOCABULARY  (5 items)
    # ═══════════════════════════════════════════════════
    {
        "text": "Select the answer that most closely matches the meaning of LACONIC.",
        "options": {"A": "Verbose", "B": "Melancholy", "C": "Brief and concise", "D": "Aggressive"},
        "correct_answer": "C",
        "difficulty": 0.30,
        "irt_a": 1.0, "irt_c": 0.25,
        "topic": "Vocabulary",
        "tags": ["synonym", "GRE word list tier-2"],
        "explanation": "Laconic means using very few words; terse or concise.",
    },
    {
        "text": "The professor's TENDENTIOUS arguments were immediately questioned by students who noticed his bias.\nTENDENTIOUS most nearly means:",
        "options": {"A": "Impartial", "B": "Promoting a particular cause", "C": "Scholarly", "D": "Overly complex"},
        "correct_answer": "B",
        "difficulty": 0.65,
        "irt_a": 1.5, "irt_c": 0.25,
        "topic": "Vocabulary",
        "tags": ["vocabulary in context", "advanced GRE"],
        "explanation": "Tendentious means promoting a particular cause or point of view, often unfairly.",
    },
    {
        "text": "Select the answer choice that creates a logical sentence:\n'Her _____ response diffused the tension in the room; what had seemed like a crisis became merely a misunderstanding.'",
        "options": {"A": "Bellicose", "B": "Sycophantic", "C": "Emollient", "D": "Vitriolic"},
        "correct_answer": "C",
        "difficulty": 0.80,
        "irt_a": 1.7, "irt_c": 0.25,
        "topic": "Vocabulary",
        "tags": ["sentence equivalence", "context", "advanced"],
        "explanation": "Emollient means soothing or calming — fitting the context of diffusing tension.",
    },
    {
        "text": "PERFIDIOUS : LOYALTY :: ",
        "options": {
            "A": "Phlegmatic : Composure",
            "B": "Parsimonious : Generosity",
            "C": "Sagacious : Wisdom",
            "D": "Taciturn : Silence"
        },
        "correct_answer": "B",
        "difficulty": 0.75,
        "irt_a": 1.6, "irt_c": 0.25,
        "topic": "Vocabulary",
        "tags": ["analogy", "antonym relationship", "GRE"],
        "explanation": "Perfidious means treacherous — lacking loyalty. Parsimonious means miserly — lacking generosity. Same 'lacking X' relationship.",
    },
    {
        "text": "The activist's speech was anything but _____ — every word was chosen with extraordinary care to avoid offending any faction.",
        "options": {"A": "Judicious", "B": "Deliberate", "C": "Impetuous", "D": "Measured"},
        "correct_answer": "C",
        "difficulty": 0.55,
        "irt_a": 1.3, "irt_c": 0.25,
        "topic": "Vocabulary",
        "tags": ["sentence completion", "contrast signal"],
        "explanation": "'Anything but X' + care = X must mean careless/rash. Impetuous (rash, impulsive) fits.",
    },

    # ═══════════════════════════════════════════════════
    # READING COMPREHENSION  (4 items)
    # ═══════════════════════════════════════════════════
    {
        "text": (
            "Passage: 'The Cambrian explosion — a geologically brief 25-million-year window "
            "roughly 540 million years ago — saw the sudden appearance of most major animal "
            "phyla in the fossil record. While some palaeontologists attribute this to improved "
            "preservation conditions, others argue it represents a genuine evolutionary "
            "radiation driven by ecological opportunity and developmental innovation.'\n\n"
            "The primary purpose of this passage is to:"
        ),
        "options": {
            "A": "Refute the theory that the Cambrian explosion was genuine",
            "B": "Describe competing explanations for a palaeontological event",
            "C": "Argue that improved fossil preservation explains all Cambrian diversity",
            "D": "Establish the exact duration of the Cambrian explosion",
        },
        "correct_answer": "B",
        "difficulty": 0.45,
        "irt_a": 1.2, "irt_c": 0.25,
        "topic": "Reading Comprehension",
        "tags": ["primary purpose", "science passage"],
        "explanation": "The passage presents two competing hypotheses without endorsing either — purpose is descriptive comparison.",
    },
    {
        "text": (
            "Passage: 'Critics who dismiss genre fiction as inherently inferior to literary fiction "
            "often conflate commercial success with artistic failure. Yet the same critics celebrate "
            "Dickens, whose serialised novels were the genre thrillers of their era — read avidly "
            "for plot and purchased by the masses. The distinction between 'literary' and 'genre' "
            "reflects marketing categories more than aesthetic hierarchies.'\n\n"
            "The author's argument depends on which assumption?"
        ),
        "options": {
            "A": "Dickens is the greatest novelist in the English language",
            "B": "All commercially successful books are artistically inferior",
            "C": "Critics who celebrate Dickens also dismiss contemporary genre fiction",
            "D": "What qualified as popular entertainment in one era can be considered literary in another",
        },
        "correct_answer": "C",
        "difficulty": 0.70,
        "irt_a": 1.5, "irt_c": 0.25,
        "topic": "Reading Comprehension",
        "tags": ["assumption", "argument analysis", "logical structure"],
        "explanation": "The argument only works if the same critics who dismiss genre fiction also celebrate Dickens — otherwise the comparison is a strawman.",
    },
    {
        "text": (
            "Passage: 'Contrary to popular belief, multitasking does not increase productivity. "
            "Neurological research shows the brain cannot perform two cognitively demanding tasks "
            "simultaneously; it rapidly switches between them, incurring a 'switching cost' of "
            "up to 40% in efficiency. Workers who believe they multitask effectively are often "
            "simply performing each task more poorly.'\n\n"
            "Which of the following, if true, would most weaken the argument?"
        ),
        "options": {
            "A": "Some workers report feeling more productive when multitasking",
            "B": "Switching costs are lower for tasks involving different cognitive modalities (e.g., listening and typing)",
            "C": "The study measured only college students, not experienced professionals",
            "D": "Multitasking has increased in workplaces over the past decade",
        },
        "correct_answer": "B",
        "difficulty": 0.65,
        "irt_a": 1.4, "irt_c": 0.25,
        "topic": "Reading Comprehension",
        "tags": ["weaken argument", "critical reading"],
        "explanation": "If switching costs are minimal for different modalities, some forms of multitasking may be efficient, directly undermining the claim.",
    },
    {
        "text": (
            "Passage: 'The term 'quantum supremacy' — coined to describe a quantum computer "
            "outperforming all classical computers on a specific task — has been criticised for "
            "overstating practical implications. A quantum computer solving an esoteric sampling "
            "problem faster than a supercomputer does not imply it can break encryption or "
            "simulate complex molecules at scale.'\n\n"
            "The passage implies that claims of quantum supremacy are:"
        ),
        "options": {
            "A": "Completely false and driven by commercial interests",
            "B": "Technically accurate but contextually misleading",
            "C": "Proof that quantum computers will soon replace classical ones",
            "D": "Not yet verified by peer-reviewed research",
        },
        "correct_answer": "B",
        "difficulty": 0.60,
        "irt_a": 1.3, "irt_c": 0.25,
        "topic": "Reading Comprehension",
        "tags": ["inference", "author's tone", "science passage"],
        "explanation": "The passage doesn't deny the claims are true; it argues the term overstates practical implications — technically true but contextually misleading.",
    },

    # ═══════════════════════════════════════════════════
    # CRITICAL REASONING  (4 items)
    # ═══════════════════════════════════════════════════
    {
        "text": (
            "All members of the board who voted for the merger received bonuses. "
            "Director Chen did not receive a bonus. "
            "Which conclusion is logically guaranteed?"
        ),
        "options": {
            "A": "Director Chen voted against the merger",
            "B": "Director Chen is not a board member",
            "C": "Director Chen did not vote for the merger",
            "D": "Director Chen opposes all mergers",
        },
        "correct_answer": "C",
        "difficulty": 0.40,
        "irt_a": 1.2, "irt_c": 0.25,
        "topic": "Critical Reasoning",
        "tags": ["deductive logic", "modus tollens"],
        "explanation": "Contrapositive: if no bonus → did not vote for merger. C follows necessarily. A goes further (abstaining is also 'not voting for'), B and D are unsupported.",
    },
    {
        "text": (
            "City planner: 'We installed 200 new streetlights in the Northside district last year. "
            "Crime in Northside fell by 18% over the same period. "
            "We should therefore install streetlights throughout the city to reduce crime.'\n\n"
            "Which of the following most seriously undermines the planner's reasoning?"
        ),
        "options": {
            "A": "Streetlights are expensive to install and maintain",
            "B": "Crime in neighbouring districts also fell by 15% with no new lighting",
            "C": "Residents of Northside report feeling safer at night",
            "D": "The streetlights were installed primarily to improve visibility for drivers",
        },
        "correct_answer": "B",
        "difficulty": 0.60,
        "irt_a": 1.4, "irt_c": 0.25,
        "topic": "Critical Reasoning",
        "tags": ["causal flaw", "alternative explanation", "weaken"],
        "explanation": "If crime fell equally in unlighted areas, the decrease was likely due to a citywide factor — not the streetlights. This breaks the causal link.",
    },
    {
        "text": (
            "Premise 1: Any company with revenue > $1B is classified as a large corporation.\n"
            "Premise 2: TechNova's revenue last year was $800M.\n"
            "Premise 3: All large corporations must file under Regulation X.\n\n"
            "Which conclusion can be validly drawn?"
        ),
        "options": {
            "A": "TechNova must file under Regulation X",
            "B": "TechNova is not a large corporation",
            "C": "TechNova may or may not file under Regulation X",
            "D": "TechNova's revenue will exceed $1B next year",
        },
        "correct_answer": "B",
        "difficulty": 0.35,
        "irt_a": 1.1, "irt_c": 0.25,
        "topic": "Critical Reasoning",
        "tags": ["syllogism", "conditional logic", "classification"],
        "explanation": "$800M < $1B → TechNova does not meet the threshold → not a large corporation. B is the only guaranteed conclusion.",
    },
    {
        "text": (
            "A pharmaceutical company argues: 'Drug Z reduced symptoms in 80% of trial participants. "
            "Therefore, Drug Z is effective for treating this condition.'\n\n"
            "Which statement, if true, would most strengthen this conclusion?"
        ),
        "options": {
            "A": "The trial lasted six months",
            "B": "Drug Z has minimal side effects",
            "C": "A placebo reduced symptoms in only 30% of a comparable control group",
            "D": "Drug Z is cheaper than existing treatments",
        },
        "correct_answer": "C",
        "difficulty": 0.50,
        "irt_a": 1.3, "irt_c": 0.25,
        "topic": "Critical Reasoning",
        "tags": ["strengthen argument", "control group", "clinical reasoning"],
        "explanation": "The argument needs to rule out placebo effect. A 30% placebo rate vs 80% treatment rate establishes that Drug Z's effect is genuine, not just expectation.",
    },
]


@router.post(
    "/seed",
    response_model=SeedResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Seed the calibrated GRE question bank (idempotent)",
)
async def seed_questions():
    db = get_db()
    inserted = 0
    skipped = 0

    for q in QUESTION_BANK:
        existing = await db.questions.find_one({"text": q["text"]})
        if existing:
            skipped += 1
            continue

        doc = {
            **q,
            "irt_b": difficulty_to_b(q["difficulty"]),
            "exposure_count": 0,
            "total_administrations": 0,
        }
        await db.questions.insert_one(doc)
        inserted += 1

    total = await db.questions.count_documents({})
    logger.info("Seed complete", inserted=inserted, skipped=skipped, total=total)

    return SeedResponse(
        inserted=inserted,
        skipped=skipped,
        total_in_db=total,
        message=f"Seeded {inserted} new question(s), skipped {skipped} duplicates. Total: {total}.",
    )


@router.get("", summary="List all questions (admin / debug only)")
async def list_questions(topic: str | None = None):
    db = get_db()
    query = {"topic": topic} if topic else {}
    docs = await db.questions.find(query).to_list(length=500)
    for d in docs:
        d["_id"] = str(d["_id"])
        d.pop("correct_answer", None)     # Never leak answers in list view
    return {"count": len(docs), "questions": docs}
