import streamlit as st
import csv
import json
import io
import sys
import os

st.set_page_config(
    page_title="Redrob Candidate Ranker",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 Redrob Hackathon — Candidate Ranking Demo")
st.markdown("""
**Intelligent Candidate Discovery & Ranking System**  
Upload a sample candidates JSON file to see the ranker in action.
""")

# Import the ranker
sys.path.insert(0, os.path.dirname(__file__))
try:
    import rank as ranker
    RANKER_LOADED = True
except Exception as e:
    RANKER_LOADED = False
    st.error(f"Could not load ranker: {e}")

st.sidebar.header("ℹ️ How It Works")
st.sidebar.markdown("""
**Scoring Architecture:**
```
final_score = (
  0.35 × career_title_score
+ 0.30 × skills_score
+ 0.15 × experience_score
+ 0.10 × location_score
+ 0.05 × education_score
) × behavioral_multiplier
```

**Key Features:**
- ✅ Anti-keyword-stuffing (weights by duration + endorsements)
- ✅ Honeypot detection
- ✅ 23 Redrob behavioral signals
- ✅ CPU-only, no external APIs
- ✅ ~2 min for 100K candidates
""")

st.sidebar.header("📊 Scoring Details")
st.sidebar.markdown("""
**Career/Title (35%):** ML/AI role titles weighted by company type (product vs services)

**Skills (30%):** Weighted by `duration_months × endorsements` — resists keyword stuffing

**Experience (15%):** 6-8 years = ideal; outside range penalized

**Location (10%):** India preferred cities boosted; willing to relocate = partial credit

**Education (5%):** Institution tier + field relevance

**Behavioral Multiplier:** `last_active_date`, `recruiter_response_rate`, `notice_period`, `github_activity_score`, `interview_completion_rate`
""")

st.header("📁 Upload Candidates")

col1, col2 = st.columns([2, 1])
with col1:
    uploaded_file = st.file_uploader(
        "Upload candidates JSON file (array of candidates, ≤100 for demo)",
        type=["json"],
        help="Upload sample_candidates.json or any subset of candidates.jsonl converted to JSON array"
    )

with col2:
    st.info("💡 Use `sample_candidates.json` from the hackathon bundle for a quick demo.")

if uploaded_file and RANKER_LOADED:
    try:
        raw = uploaded_file.read().decode("utf-8")
        candidates = json.loads(raw)
        if not isinstance(candidates, list):
            candidates = [candidates]

        st.success(f"✅ Loaded {len(candidates)} candidates")

        if len(candidates) > 100:
            st.warning("⚠️ Showing only first 100 candidates for demo purposes.")
            candidates = candidates[:100]

        if st.button("🚀 Run Ranker", type="primary"):
            with st.spinner(f"Ranking {len(candidates)} candidates..."):
                import heapq

                heap = []
                honeypots_found = []
                top_n = min(len(candidates), 100)

                for candidate in candidates:
                    if ranker.detect_honeypot(candidate):
                        honeypots_found.append(candidate.get("candidate_id", "?"))
                        continue
                    score, scores = ranker.score_candidate(candidate)
                    if score < 0:
                        continue
                    cid = candidate["candidate_id"]
                    entry = (score, cid, scores, candidate)
                    if len(heap) < top_n:
                        heapq.heappush(heap, entry)
                    else:
                        worst_score, worst_cid = heap[0][0], heap[0][1]
                        if score > worst_score or (score == worst_score and cid < worst_cid):
                            heapq.heapreplace(heap, entry)

                top = sorted(heap, key=lambda x: (-x[0], x[1]))

            # Build results
            rows = []
            for rank, (score, cid, scores, candidate) in enumerate(top, start=1):
                profile = candidate.get("profile", {})
                reasoning = ranker.build_reasoning(candidate, scores, scores.get("b_mult", 1.0))
                rows.append({
                    "Rank": rank,
                    "Candidate ID": cid,
                    "Title": profile.get("current_title", "?"),
                    "Company": profile.get("current_company", "?"),
                    "Experience (yrs)": profile.get("years_of_experience", 0),
                    "Location": f"{profile.get('location','?')}, {profile.get('country','?')}",
                    "Score": f"{score:.4f}",
                    "Career": f"{scores['career']:.2f}",
                    "Skills": f"{scores['skills']:.2f}",
                    "Mult": f"{scores['b_mult']:.2f}",
                    "Reasoning": reasoning,
                })

            if honeypots_found:
                st.warning(f"🍯 {len(honeypots_found)} honeypot(s) detected and excluded: {', '.join(honeypots_found[:5])}")

            st.success(f"✅ Ranked {len(rows)} candidates")

            # Show table
            st.header("📊 Rankings")
            import pandas as pd
            df = pd.DataFrame(rows)
            display_cols = ["Rank", "Candidate ID", "Title", "Company", "Experience (yrs)", "Location", "Score", "Career", "Skills", "Mult"]
            st.dataframe(df[display_cols], use_container_width=True, hide_index=True)

            # Show reasoning for top 5
            st.header("💬 Top 5 Reasoning")
            for row in rows[:5]:
                with st.expander(f"#{row['Rank']} — {row['Title']} @ {row['Company']} (score: {row['Score']})"):
                    st.write(row["Reasoning"])

            # Download CSV
            st.header("⬇️ Download Results")
            csv_buf = io.StringIO()
            writer = csv.writer(csv_buf)
            writer.writerow(["candidate_id", "rank", "score", "reasoning"])
            for row in rows:
                writer.writerow([row["Candidate ID"], row["Rank"], row["Score"], row["Reasoning"]])

            st.download_button(
                label="📥 Download submission.csv",
                data=csv_buf.getvalue(),
                file_name="submission.csv",
                mime="text/csv",
            )

    except json.JSONDecodeError as e:
        st.error(f"Invalid JSON file: {e}")
    except Exception as e:
        st.error(f"Error: {e}")
        import traceback
        st.code(traceback.format_exc())

elif not RANKER_LOADED:
    st.error("Ranker module not loaded. Make sure rank.py is in the same directory.")
else:
    st.info("👆 Upload a candidates JSON file to get started.")

st.divider()
st.caption("Redrob Hackathon — Intelligent Candidate Discovery & Ranking Challenge | Solo submission")
