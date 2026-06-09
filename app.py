import gradio as gr
import csv
import json
import io
import sys
import os
import heapq

sys.path.insert(0, os.path.dirname(__file__))
import rank as ranker


def run_ranker(file_obj):
    if file_obj is None:
        return None, "⚠️ Please upload a candidates JSON file."

    try:
        raw = file_obj.decode("utf-8") if isinstance(file_obj, bytes) else open(file_obj, "r", encoding="utf-8").read()
        candidates = json.loads(raw)
        if not isinstance(candidates, list):
            candidates = [candidates]
    except Exception as e:
        return None, f"❌ Error reading file: {e}"

    if len(candidates) > 100:
        candidates = candidates[:100]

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

    rows = []
    for rank_pos, (score, cid, scores, candidate) in enumerate(top, start=1):
        profile = candidate.get("profile", {})
        reasoning = ranker.build_reasoning(candidate, scores, scores.get("b_mult", 1.0))
        rows.append([
            rank_pos,
            cid,
            profile.get("current_title", "?"),
            profile.get("current_company", "?"),
            profile.get("years_of_experience", 0),
            f"{profile.get('location','?')}, {profile.get('country','?')}",
            f"{score:.4f}",
            f"{scores['career']:.2f}",
            f"{scores['skills']:.2f}",
            f"{scores['b_mult']:.2f}",
            reasoning,
        ])

    # Write downloadable CSV
    csv_buf = io.StringIO()
    writer = csv.writer(csv_buf)
    writer.writerow(["candidate_id", "rank", "score", "reasoning"])
    for row in rows:
        writer.writerow([row[1], row[0], row[6], row[10]])

    # Save CSV to temp file for download
    csv_path = "/tmp/submission.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        f.write(csv_buf.getvalue())

    honeypot_msg = f"\n🍯 {len(honeypots_found)} honeypot(s) excluded." if honeypots_found else ""
    status = f"✅ Ranked {len(rows)} candidates from {len(candidates)} uploaded.{honeypot_msg}"

    # Return just the display columns (no reasoning in table for readability)
    display_rows = [r[:10] for r in rows]
    headers = ["Rank", "Candidate ID", "Title", "Company", "Exp(yrs)", "Location", "Score", "Career", "Skills", "Mult"]

    return display_rows, csv_path, status


with gr.Blocks(title="Redrob Candidate Ranker", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🎯 Redrob Hackathon — Candidate Ranking Demo
    **Intelligent Candidate Discovery & Ranking System**  
    Upload a `sample_candidates.json` file to rank candidates for the Senior AI Engineer role.
    """)

    with gr.Row():
        with gr.Column(scale=2):
            file_input = gr.File(label="📁 Upload candidates JSON (≤100 candidates)", file_types=[".json"])
            run_btn = gr.Button("🚀 Run Ranker", variant="primary")
            status_box = gr.Textbox(label="Status", interactive=False)

        with gr.Column(scale=1):
            gr.Markdown("""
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
            **Key features:**
            - Anti-keyword-stuffing (weights by duration + endorsements)
            - Honeypot detection
            - 23 Redrob behavioral signals
            - CPU-only, ~2 min for 100K candidates
            """)

    results_table = gr.Dataframe(
        headers=["Rank", "Candidate ID", "Title", "Company", "Exp(yrs)", "Location", "Score", "Career", "Skills", "Mult"],
        label="📊 Rankings",
        interactive=False,
        wrap=True,
    )

    csv_output = gr.File(label="⬇️ Download submission.csv")

    run_btn.click(
        fn=run_ranker,
        inputs=[file_input],
        outputs=[results_table, csv_output, status_box],
    )

    gr.Markdown("---\n*Redrob Hackathon — Solo submission by Aryan Goyal (ROVENOM3)*")


if __name__ == "__main__":
    demo.launch()
