#!/usr/bin/env python3
"""
Redrob Hackathon — Intelligent Candidate Ranking System
Usage: python rank.py --candidates ./candidates.jsonl --out ./submission.csv

Scoring architecture:
  final_score = (
      0.35 * career_title_score
    + 0.30 * skills_score
    + 0.15 * experience_score
    + 0.10 * location_score
    + 0.05 * education_score
  ) * behavioral_multiplier(redrob_signals)

Compute budget: <= 5 min wall-clock, <= 16 GB RAM, CPU only, no network.
"""

import argparse
import csv
import gzip
import heapq
import json
import re
import sys
from datetime import date, datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TODAY = date.today()

# --- Skill relevance tiers (name -> tier score 0.0-1.0) ---
SKILL_TIER = {}

# Tier 1: Core required skills (must-have per JD)
for s in [
    "sentence-transformers", "sentence transformers", "embeddings", "text embeddings",
    "dense retrieval", "bi-encoder", "cross-encoder",
    "bge", "e5", "openai embeddings", "cohere embeddings",
    "pinecone", "weaviate", "qdrant", "milvus", "chroma", "faiss",
    "elasticsearch", "opensearch", "solr",
    "hybrid search", "hybrid retrieval", "bm25", "sparse retrieval",
    "vector search", "vector database", "vector db", "ann",
    "rag", "retrieval augmented generation",
    "ranking", "learning to rank", "ltr",
    "ndcg", "mrr", "map", "precision@k", "recall@k",
    "a/b testing", "ab testing", "online evaluation", "offline evaluation",
    "information retrieval", "ir",
    "python", "pyspark",
]:
    SKILL_TIER[s.lower()] = 1.0

# Tier 2: Bonus skills (nice-to-have per JD)
for s in [
    "lora", "qlora", "peft", "fine-tuning llms", "fine tuning", "finetuning",
    "llm", "llms", "large language models", "gpt", "bert", "transformers",
    "xgboost", "lightgbm", "gradient boosting",
    "recsys", "recommendation systems", "recommender systems",
    "search", "semantic search",
    "mlflow", "weights & biases", "wandb", "experiment tracking",
    "pytorch", "tensorflow", "keras", "hugging face", "huggingface",
    "scikit-learn", "sklearn",
    "fastapi", "flask", "bentoml", "triton",
    "docker", "kubernetes", "mlops", "ml pipelines",
    "airflow", "kafka", "spark",
    "distributed systems", "distributed computing",
    "sql", "postgresql", "mysql",
    "aws", "gcp", "azure",
    "nlp", "natural language processing",
    "text classification", "named entity recognition", "ner",
    "feature engineering", "feature store",
]:
    if s.lower() not in SKILL_TIER:
        SKILL_TIER[s.lower()] = 0.55

# Tier 3: Neutral general ML/engineering skills
for s in [
    "machine learning", "deep learning", "neural networks",
    "data science", "statistics", "statistical modeling",
    "data engineering", "databricks", "snowflake", "bigquery",
    "java", "scala", "go", "c++",
    "git", "github", "agile", "scrum",
    "pandas", "numpy", "matplotlib", "seaborn",
]:
    if s.lower() not in SKILL_TIER:
        SKILL_TIER[s.lower()] = 0.20

# Negative tier: CV/speech/robotics with no NLP/IR context
NEGATIVE_SKILLS = {
    "image classification", "object detection", "computer vision",
    "image segmentation", "yolo", "resnet", "cnn",
    "speech recognition", "tts", "text to speech", "asr",
    "robotics", "ros", "slam",
    "photoshop", "illustrator", "figma", "ui/ux", "graphic design",
    "accounting", "excel", "powerpoint", "word",
    "marketing", "seo", "content writing", "copywriting",
    "six sigma", "lean", "erp", "sap",
}

# --- Career title relevance ---
TITLE_SCORES = {
    # Strong positive — directly relevant
    "ml engineer": 1.0,
    "machine learning engineer": 1.0,
    "ai engineer": 1.0,
    "applied scientist": 1.0,
    "applied ml engineer": 1.0,
    "senior ml engineer": 1.0,
    "senior ai engineer": 1.0,
    "staff ml engineer": 1.0,
    "principal ml engineer": 1.0,
    "data scientist": 0.85,
    "senior data scientist": 0.85,
    "research engineer": 0.80,  # production research, not pure academic
    "nlp engineer": 1.0,
    "search engineer": 1.0,
    "ranking engineer": 1.0,
    "recommendation engineer": 1.0,
    "ml infrastructure engineer": 0.90,
    "ml platform engineer": 0.90,
    "mlops engineer": 0.80,
    "software engineer ml": 0.80,
    "software engineer, ml": 0.80,
    # Medium — adjacent, could work
    "data engineer": 0.40,
    "analytics engineer": 0.35,
    "software engineer": 0.30,
    "backend engineer": 0.25,
    "full stack engineer": 0.20,
    "research scientist": 0.50,  # penalized for research-only signal
    "junior ml engineer": 0.60,  # lower experience tier
    # Weak / negative — not the right profile
    "product manager": 0.10,
    "project manager": 0.08,
    "hr manager": 0.02,
    "marketing manager": 0.02,
    "operations manager": 0.03,
    "sales executive": 0.02,
    "content writer": 0.02,
    "accountant": 0.01,
    "business analyst": 0.10,
    "graphic designer": 0.01,
    "customer support": 0.01,
    "civil engineer": 0.02,
    "mechanical engineer": 0.02,
}

# --- Company type classification ---
PURE_SERVICES = {
    "tcs", "tata consultancy services",
    "infosys", "wipro", "accenture",
    "cognizant", "capgemini", "hcl",
    "tech mahindra", "mphasis", "hexaware",
    "mindtree",  # now merged with LTI but historically services
}

PRODUCT_COMPANIES_SIGNALS = {
    "startup", "saas", "fintech", "edtech", "healthtech", "product",
    "platform", "ai", "ml", "analytics", "intelligence",
}

# --- Location ---
PREFERRED_CITIES = [
    "pune", "noida", "delhi", "gurugram", "gurgaon", "new delhi",
    "mumbai", "bombay", "hyderabad", "bengaluru", "bangalore",
    "ncr", "greater noida", "faridabad",
]

# ---------------------------------------------------------------------------
# Honeypot Detection
# ---------------------------------------------------------------------------

def detect_honeypot(candidate: dict) -> bool:
    """
    Returns True if candidate looks like a honeypot (impossible profile).
    Honeypots: expert skills with 0 duration, timeline contradictions, etc.
    """
    cid = candidate.get("candidate_id", "?")

    # Check 1: Expert proficiency with 0 months duration (impossible)
    skills = candidate.get("skills", [])
    expert_zero_duration = sum(
        1 for s in skills
        if s.get("proficiency") == "expert" and s.get("duration_months", 1) == 0
    )
    if expert_zero_duration >= 3:
        return True

    # Check 2: Career timeline inconsistency
    career = candidate.get("career_history", [])
    for job in career:
        try:
            start = date.fromisoformat(job["start_date"])
            end_s = job.get("end_date")
            end = date.fromisoformat(end_s) if end_s else TODAY
            actual_months = max(0, (end.year - start.year) * 12 + (end.month - start.month))
            stated_months = job.get("duration_months", actual_months)
            # Allow 6-month tolerance; flag large discrepancies
            if abs(actual_months - stated_months) > 24 and stated_months > 0:
                return True
        except (KeyError, ValueError, TypeError):
            pass

    # Check 3: Stated years_of_experience vs total career duration
    stated_years = candidate.get("profile", {}).get("years_of_experience", 0)
    total_months = sum(j.get("duration_months", 0) for j in career)
    total_years = total_months / 12.0
    if stated_years > 0 and total_years > 0:
        ratio = stated_years / max(total_years, 0.1)
        if ratio > 2.5 or (stated_years > 10 and total_years < 2):
            return True

    # Check 4: All skills claimed expert with 0 endorsements across the board
    if len(skills) >= 8:
        all_expert_no_endorse = all(
            s.get("proficiency") in ("expert", "advanced") and s.get("endorsements", 0) == 0
            for s in skills
        )
        if all_expert_no_endorse:
            return True

    return False


# ---------------------------------------------------------------------------
# Scoring Components
# ---------------------------------------------------------------------------

def _normalize_title(title: str) -> str:
    return re.sub(r"\s+", " ", title.lower().strip())


def score_career_title(candidate: dict) -> tuple[float, str]:
    """
    Returns (score 0-1, reasoning_fragment).
    Weights titles by duration and penalizes pure-services company histories.
    """
    career = candidate.get("career_history", [])
    if not career:
        return 0.0, "no career history"

    total_weighted = 0.0
    total_months = 0
    role_notes = []
    ml_ai_months = 0
    all_services = True

    for job in career:
        title = _normalize_title(job.get("title", ""))
        duration = job.get("duration_months", 0)
        company = job.get("company", "").lower()
        desc = job.get("description", "").lower()
        industry = job.get("industry", "").lower()

        # Title score
        t_score = 0.0
        for key, val in TITLE_SCORES.items():
            if key in title:
                t_score = max(t_score, val)
        # Fallback fuzzy match for compound titles
        if t_score == 0.0:
            if "ml" in title or "machine learning" in title:
                t_score = 0.70
            elif "ai" in title or "artificial intelligence" in title:
                t_score = 0.70
            elif "data sci" in title:
                t_score = 0.75
            elif "nlp" in title or "search" in title or "ranking" in title:
                t_score = 0.85
            elif "data engineer" in title or "analytics engineer" in title:
                t_score = 0.35
            elif "software engineer" in title or "sde" in title:
                t_score = 0.25
            elif "research" in title:
                t_score = 0.45

        # Company type multiplier
        is_services = any(s in company for s in PURE_SERVICES)
        if not is_services:
            # Check industry signal
            is_services = "it services" in industry or "consulting" in industry
        if not is_services:
            all_services = False
            company_mult = 1.0
        else:
            company_mult = 0.45

        # ML/AI months tracking (for experience component)
        if t_score >= 0.70:
            ml_ai_months += duration

        weighted = t_score * company_mult * duration
        total_weighted += weighted
        total_months += duration

        if t_score >= 0.60 and duration >= 12:
            company_display = job.get("company", "?")
            role_notes.append(f"{job.get('title', '?')} @ {company_display} ({duration}mo)")

    score = total_weighted / max(total_months, 1)

    # Penalty: entire career at services companies
    if all_services and len(career) >= 2:
        score *= 0.55

    note = "; ".join(role_notes[:3]) if role_notes else "non-ML career"
    return min(score, 1.0), note, ml_ai_months


def score_skills(candidate: dict) -> tuple[float, str]:
    """
    Returns (score 0-1, reasoning_fragment).
    Weights skills by duration_months and endorsements (anti-stuffing).
    Also detects pure CV/speech background.
    """
    skills = candidate.get("skills", [])
    if not skills:
        return 0.0, "no skills listed"

    # Also check career descriptions for implicit skill evidence
    career_text = " ".join(
        j.get("description", "") for j in candidate.get("career_history", [])
    ).lower()

    total_score = 0.0
    max_possible = 0.0
    positive_skills = []
    negative_count = 0
    positive_count = 0

    for skill in skills:
        name = skill.get("name", "").lower().strip()
        proficiency = skill.get("proficiency", "beginner")
        endorsements = skill.get("endorsements", 0)
        duration = skill.get("duration_months", 0)

        # Proficiency multiplier
        prof_mult = {"beginner": 0.4, "intermediate": 0.7, "advanced": 0.9, "expert": 1.0}.get(proficiency, 0.5)

        # Trust multiplier: endorsements + duration (anti-keyword-stuffing)
        duration_trust = min(1.0, duration / 18.0)  # full trust at 18+ months
        endorse_trust = min(1.0, (1 + endorsements) / 10.0)  # full trust at 10+ endorsements
        trust = max(0.15, (duration_trust + endorse_trust) / 2.0)

        # Look up tier
        tier_score = SKILL_TIER.get(name, 0.0)

        # Fuzzy match for compound names
        if tier_score == 0.0:
            for key, val in SKILL_TIER.items():
                if len(key) > 4 and key in name:
                    tier_score = max(tier_score, val)
                    break

        # Check negative skills
        if name in NEGATIVE_SKILLS:
            negative_count += 1

        weighted = tier_score * prof_mult * trust
        total_score += weighted
        max_possible += prof_mult  # theoretical max for this slot

        if tier_score >= 0.55 and trust > 0.3:
            positive_skills.append(skill.get("name", name))
            positive_count += 1

    # Also check career descriptions for implicit skill signals
    desc_bonus = 0.0
    for keyword, val in SKILL_TIER.items():
        if val >= 0.80 and keyword in career_text:
            desc_bonus += val * 0.15  # partial credit for implicit evidence

    total_score += min(desc_bonus, 0.3)

    # Normalize
    raw_score = total_score / max(len(skills), 1)
    score = min(raw_score * 2.0, 1.0)  # scale up since individual contributions are small

    # Penalty: predominantly negative skills with no positive ones
    if negative_count > 5 and positive_count < 2:
        score *= 0.30

    skill_note = ", ".join(positive_skills[:4]) if positive_skills else "no relevant skills"
    return score, skill_note


def score_experience(candidate: dict, ml_ai_months: float = 0) -> tuple[float, str]:
    """Returns (score 0-1, reasoning_fragment)."""
    years = candidate.get("profile", {}).get("years_of_experience", 0)

    if 6 <= years <= 8:
        score = 1.0
    elif 5 <= years < 6:
        score = 0.90
    elif 8 < years <= 9:
        score = 0.90
    elif 4 <= years < 5:
        score = 0.70
    elif 9 < years <= 12:
        score = 0.75
    elif 12 < years <= 15:
        score = 0.65
    else:
        score = 0.30  # Too junior or very senior

    # Bonus for significant ML/AI-specific experience
    ml_ai_years = ml_ai_months / 12.0
    if ml_ai_years >= 4:
        score = min(score * 1.10, 1.0)
    elif ml_ai_years >= 2:
        score = min(score * 1.05, 1.0)

    note = f"{years}y total, ~{ml_ai_years:.1f}y ML/AI"
    return score, note


def score_location(candidate: dict) -> tuple[float, str]:
    """Returns (score 0-1, reasoning_fragment)."""
    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})

    location = profile.get("location", "").lower()
    country = profile.get("country", "").lower()
    willing = signals.get("willing_to_relocate", False)
    work_mode = signals.get("preferred_work_mode", "flexible")

    in_india = "india" in country
    in_preferred = any(city in location for city in PREFERRED_CITIES)

    if in_india and in_preferred:
        score = 1.0
    elif in_india:
        score = 0.70
    elif willing:
        score = 0.35
    else:
        score = 0.10

    # Small boost for hybrid/onsite preference (JD is hybrid)
    if work_mode in ("onsite", "hybrid"):
        score = min(score * 1.05, 1.0)

    note = f"{profile.get('location', '?')}, {profile.get('country', '?')}"
    if willing and not in_india:
        note += " (willing to relocate)"
    return score, note


def score_education(candidate: dict) -> tuple[float, str]:
    """Returns (score 0-1, reasoning_fragment)."""
    education = candidate.get("education", [])
    if not education:
        return 0.3, "no education listed"

    tier_map = {"tier_1": 1.0, "tier_2": 0.80, "tier_3": 0.55, "tier_4": 0.30, "unknown": 0.40}
    relevant_fields = {"machine learning", "computer science", "artificial intelligence",
                       "data science", "mathematics", "statistics", "electronics",
                       "electrical engineering", "information technology"}
    advanced_degrees = {"m.tech", "m.s.", "ms", "msc", "m.sc", "phd", "ph.d", "m.e.", "mtech"}

    best_score = 0.0
    best_note = ""
    for edu in education:
        tier = edu.get("tier", "unknown")
        field = edu.get("field_of_study", "").lower()
        degree = edu.get("degree", "").lower()
        institution = edu.get("institution", "?")

        base = tier_map.get(tier, 0.40)

        field_bonus = 0.0
        if any(f in field for f in relevant_fields):
            field_bonus = 0.10

        degree_bonus = 0.0
        if any(d in degree for d in advanced_degrees):
            degree_bonus = 0.05

        edu_score = min(base + field_bonus + degree_bonus, 1.0)
        if edu_score > best_score:
            best_score = edu_score
            best_note = f"{edu.get('degree','?')} {field} @ {institution} ({tier})"

    return best_score, best_note


# ---------------------------------------------------------------------------
# Behavioral Signal Multiplier
# ---------------------------------------------------------------------------

def behavioral_multiplier(signals: dict) -> float:
    """Compute a multiplier (typically 0.3-1.35) based on 23 Redrob signals."""
    m = 1.0

    # --- Availability ---
    if not signals.get("open_to_work_flag", False):
        m *= 0.85

    # --- Recency decay ---
    try:
        last_active = date.fromisoformat(signals["last_active_date"])
        days_inactive = (TODAY - last_active).days
        if days_inactive > 365:
            m *= 0.40
        elif days_inactive > 180:
            m *= 0.55
        elif days_inactive > 90:
            m *= 0.75
        elif days_inactive > 30:
            m *= 0.90
        else:
            m *= 1.12   # Active in last 30 days
    except (KeyError, ValueError, TypeError):
        pass

    # --- Recruiter response rate (CRITICAL signal) ---
    rr = signals.get("recruiter_response_rate", 0.5)
    # Low response = practically unavailable; use curved multiplier
    m *= (0.35 + 0.65 * rr)

    # --- Notice period ---
    np_days = signals.get("notice_period_days", 60)
    if np_days <= 15:
        m *= 1.10
    elif np_days <= 30:
        m *= 1.06
    elif np_days > 90:
        m *= 0.88
    elif np_days > 60:
        m *= 0.95

    # --- GitHub activity (engineering culture signal) ---
    gh = signals.get("github_activity_score", -1)
    if gh > 70:
        m *= 1.10
    elif gh > 40:
        m *= 1.06
    elif gh > 0:
        m *= 1.02
    # gh == -1: no GitHub linked → neutral

    # --- Interview completion rate (seriousness) ---
    icr = signals.get("interview_completion_rate", 0.5)
    if icr >= 0.85:
        m *= 1.07
    elif icr >= 0.60:
        m *= 1.02
    elif icr < 0.25:
        m *= 0.88

    # --- Verification signals (trust) ---
    verified = sum([
        signals.get("verified_email", False),
        signals.get("verified_phone", False),
        signals.get("linkedin_connected", False),
    ])
    if verified == 3:
        m *= 1.04
    elif verified == 0:
        m *= 0.95

    # --- Offer acceptance rate ---
    oar = signals.get("offer_acceptance_rate", -1)
    if oar >= 0.7:
        m *= 1.03
    elif 0 <= oar < 0.2:
        m *= 0.93  # Rejects most offers = hard to close

    return min(m, 1.40)  # Cap upside


# ---------------------------------------------------------------------------
# Reasoning Generator
# ---------------------------------------------------------------------------

def build_reasoning(candidate: dict, scores: dict, multiplier: float) -> str:
    """
    Generate a specific, fact-based 1-2 sentence reasoning.
    References actual profile data — no hallucination.
    """
    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})
    career = candidate.get("career_history", [])

    title = profile.get("current_title", "?")
    company = profile.get("current_company", "?")
    years = profile.get("years_of_experience", 0)
    location = profile.get("location", "?")
    country = profile.get("country", "?")

    rr = signals.get("recruiter_response_rate", -1)
    np_days = signals.get("notice_period_days", -1)
    gh = signals.get("github_activity_score", -1)
    open_to = signals.get("open_to_work_flag", False)

    try:
        last_active = date.fromisoformat(signals["last_active_date"])
        days_ago = (TODAY - last_active).days
        active_str = f"active {days_ago}d ago"
    except Exception:
        active_str = "activity unknown"

    # Sentence 1: Key qualification facts
    career_note = scores.get("career_note", "")
    skill_note = scores.get("skill_note", "")
    exp_note = scores.get("exp_note", "")

    s1 = f"{title} @ {company}; {exp_note}."
    if career_note and career_note != "non-ML career":
        s1 += f" Relevant roles: {career_note}."
    if skill_note and skill_note != "no relevant skills":
        s1 += f" Key skills: {skill_note}."

    # Sentence 2: Behavioral/availability signals + concerns
    parts = []
    if open_to:
        parts.append("open-to-work")
    if rr >= 0:
        parts.append(f"response_rate={rr:.0%}")
    parts.append(active_str)
    if np_days >= 0:
        parts.append(f"notice={np_days}d")
    if gh > 0:
        parts.append(f"github_score={gh:.0f}")

    # Honest concern if weak area
    concern = ""
    if scores["career"] < 0.25:
        concern = " Concern: non-ML career background."
    elif scores["location"] < 0.35:
        concern = f" Concern: located {location}, {country} — relocation required."
    elif signals.get("notice_period_days", 0) > 90:
        concern = f" Concern: {np_days}d notice period."
    elif rr < 0.20:
        concern = f" Concern: low recruiter response rate ({rr:.0%})."

    s2 = "Signals: " + ", ".join(parts) + "." + concern

    return (s1 + " " + s2).strip()


# ---------------------------------------------------------------------------
# Main Scoring Function
# ---------------------------------------------------------------------------

def score_candidate(candidate: dict) -> tuple[float, dict]:
    """
    Returns (final_score, scores_dict_with_notes).
    Returns (0.0, {}) if candidate is a honeypot.
    """
    if detect_honeypot(candidate):
        return -1.0, {}

    # Component 1: Career/Title
    career_result = score_career_title(candidate)
    c_score, c_note = career_result[0], career_result[1]
    ml_ai_months = career_result[2] if len(career_result) > 2 else 0

    # Component 2: Skills
    s_score, s_note = score_skills(candidate)

    # Component 3: Experience
    e_score, e_note = score_experience(candidate, ml_ai_months)

    # Component 4: Location
    l_score, l_note = score_location(candidate)

    # Component 5: Education
    ed_score, ed_note = score_education(candidate)

    # Behavioral multiplier
    signals = candidate.get("redrob_signals", {})
    b_mult = behavioral_multiplier(signals)

    # Composite
    base = (
        0.35 * c_score +
        0.30 * s_score +
        0.15 * e_score +
        0.10 * l_score +
        0.05 * ed_score
    )
    final = min(base * b_mult, 1.0)  # Clamp to [0, 1] per spec

    scores = {
        "career": c_score,
        "career_note": c_note,
        "skills": s_score,
        "skill_note": s_note,
        "exp": e_score,
        "exp_note": e_note,
        "location": l_score,
        "loc_note": l_note,
        "education": ed_score,
        "edu_note": ed_note,
        "b_mult": b_mult,
        "base": base,
        "final": final,
    }

    return final, scores


# ---------------------------------------------------------------------------
# File Loading
# ---------------------------------------------------------------------------

def iter_candidates(path: Path):
    """Stream candidates from .jsonl or .jsonl.gz file."""
    opener = gzip.open if path.suffix == ".gz" else open
    mode = "rt" if path.suffix == ".gz" else "r"
    with opener(path, mode, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Redrob Hackathon Candidate Ranker")
    parser.add_argument("--candidates", required=True, help="Path to candidates.jsonl or .jsonl.gz")
    parser.add_argument("--out", required=True, help="Output CSV path")
    parser.add_argument("--top-n", type=int, default=100, help="Number of top candidates to output")
    args = parser.parse_args()

    candidates_path = Path(args.candidates)
    if not candidates_path.exists():
        print(f"ERROR: {candidates_path} not found", file=sys.stderr)
        sys.exit(1)

    print(f"Processing candidates from: {candidates_path}", file=sys.stderr)
    print(f"Output: {args.out}", file=sys.stderr)

    # Use a min-heap of size top_n for memory efficiency.
    # Store (score, candidate_id, scores_dict, candidate) with POSITIVE scores.
    # heap[0] is always the WORST (lowest-score) candidate in the heap.
    # We replace it when a better candidate arrives.
    heap = []
    total = 0
    honeypots = 0

    for candidate in iter_candidates(candidates_path):
        total += 1
        final_score, scores = score_candidate(candidate)

        if final_score < 0:
            honeypots += 1
            continue

        cid = candidate["candidate_id"]
        # Store positive score: heap[0] = worst (lowest score) in top-N
        entry = (final_score, cid, scores, candidate)

        if len(heap) < args.top_n:
            heapq.heappush(heap, entry)
        else:
            worst_score, worst_cid = heap[0][0], heap[0][1]
            # Replace worst if new candidate is better score,
            # or same score but lower candidate_id (ascending tie-break per spec)
            if final_score > worst_score or (final_score == worst_score and cid < worst_cid):
                heapq.heapreplace(heap, entry)

        if total % 10000 == 0:
            print(f"  Processed {total:,} candidates...", file=sys.stderr)

    print(f"\nTotal processed: {total:,}", file=sys.stderr)
    print(f"Honeypots detected (excluded): {honeypots}", file=sys.stderr)
    print(f"Top-{args.top_n} candidates selected.", file=sys.stderr)

    # Sort descending by score, tie-break by candidate_id ascending (per spec)
    top = sorted(heap, key=lambda x: (-x[0], x[1]))

    # Write CSV — 6 decimal places eliminates artificial 4-decimal ties
    out_path = Path(args.out)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for rank, (score, cid, scores, candidate) in enumerate(top, start=1):
            reasoning = build_reasoning(candidate, scores, scores.get("b_mult", 1.0))
            writer.writerow([cid, rank, f"{score:.6f}", reasoning])

    print(f"\nSubmission written to: {out_path}", file=sys.stderr)
    print(f"Top-5 preview:", file=sys.stderr)
    for i, (score, cid, scores, candidate) in enumerate(top[:5], 1):
        title = candidate.get("profile", {}).get("current_title", "?")
        print(f"  #{i}: {cid} | {title} | score={score:.4f} | "
              f"career={scores['career']:.2f} skills={scores['skills']:.2f} "
              f"mult={scores['b_mult']:.2f}", file=sys.stderr)


if __name__ == "__main__":
    main()
