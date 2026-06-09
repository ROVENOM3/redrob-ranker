# Redrob Hackathon — Solo submission by Aryan Goyal (VENOMS)

**Team:** VENOMS | **Author:** Aryan Goyal | **Challenge:** Intelligent Candidate Discovery & Ranking

## 🚀 Reproduce Command

```bash
python rank.py --candidates ./candidates.jsonl --out ./submission.csv
```

That's it. No GPU, no API keys, no setup beyond Python 3.9+.

## 📦 Setup

```bash
# Clone
git clone https://github.com/ROVENOM3/redrob-ranker
cd redrob-ranker

# Install (optional — only needed for sandbox demo)
pip install -r requirements.txt

# Run ranking
python rank.py --candidates ./candidates.jsonl --out ./submission.csv

# Validate
python validate_submission.py ./submission.csv
```

## 🎯 Approach

Ranks 100,000 candidates for a **Senior AI Engineer (Founding Team)** role using a
5-component scoring model with a behavioral signal multiplier.

```
final_score = (
    0.35 × career_title_score      # Role relevance + product company multiplier
  + 0.30 × skills_score            # Weighted by duration_months × endorsements
  + 0.15 × experience_years_score  # 6-8 years ideal per JD
  + 0.10 × location_score          # India preferred cities
  + 0.05 × education_score         # Institution tier + field relevance
) × behavioral_multiplier          # 23 Redrob signals (recency, response rate, etc.)
```

**Key design decisions:**
- Skills weighted by `duration_months × endorsements` → defeats keyword stuffing
- Career history + company type (product vs IT services) → main differentiator  
- Behavioral multiplier: `recruiter_response_rate` + `last_active_date` → filters unavailable candidates
- Honeypot detection via timeline/skill-duration contradictions (61 excluded)

## ⚡ Performance

| Metric | Value |
|--------|-------|
| Runtime | ~2 minutes |
| RAM | < 1 GB |
| GPU required | ❌ None |
| Network during ranking | ❌ None |
| External APIs | ❌ None |

## 🗂️ File Structure

```
├── rank.py                    # Main ranker — the single reproduce command
├── app.py                     # Streamlit sandbox demo (HuggingFace Spaces)
├── explore.py                 # Data exploration tool
├── requirements.txt           # streamlit + pandas (for sandbox only)
├── submission_metadata.yaml   # Submission metadata
├── submission.csv             # Final submission
└── README.md                  # This file
```

## 🧪 Explore & Validate

```bash
# Preview scores on sample data
python explore.py --candidates ./sample_candidates.json

# Validate submission format
python validate_submission.py ./submission.csv
```

## 🖥️ Sandbox Demo

Live demo: [HuggingFace Spaces — ROVENOM/redrob-ranker](https://huggingface.co/spaces/ROVENOM/redrob-ranker)

Upload any `sample_candidates.json` to see the ranker produce a ranked CSV in real time.
