#!/usr/bin/env python3
"""
Data exploration script — analyze candidate pool to validate scoring weights.
Run: python explore.py --candidates ../India_runs_data_and_ai_challenge/sample_candidates.json
"""

import argparse
import json
from collections import Counter
from pathlib import Path


def load_candidates(path: Path):
    """Load from either .json (list) or .jsonl file."""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read().strip()
    if text.startswith("["):
        return json.loads(text)
    else:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", required=True)
    args = parser.parse_args()

    candidates = load_candidates(Path(args.candidates))
    print(f"Total candidates loaded: {len(candidates)}\n")

    # --- Title distribution ---
    title_counter = Counter(c["profile"]["current_title"] for c in candidates)
    print("=== Top 20 Current Titles ===")
    for title, count in title_counter.most_common(20):
        print(f"  {count:4d}  {title}")

    # --- Country distribution ---
    country_counter = Counter(c["profile"]["country"] for c in candidates)
    print("\n=== Top 10 Countries ===")
    for country, count in country_counter.most_common(10):
        print(f"  {count:4d}  {country}")

    # --- Experience distribution ---
    exp_buckets = Counter()
    for c in candidates:
        y = c["profile"]["years_of_experience"]
        if y < 2: exp_buckets["<2y"] += 1
        elif y < 4: exp_buckets["2-4y"] += 1
        elif y < 6: exp_buckets["4-6y"] += 1
        elif y < 9: exp_buckets["6-9y"] += 1
        elif y < 12: exp_buckets["9-12y"] += 1
        else: exp_buckets["12y+"] += 1
    print("\n=== Experience Distribution ===")
    for bucket in ["<2y", "2-4y", "4-6y", "6-9y", "9-12y", "12y+"]:
        print(f"  {exp_buckets[bucket]:4d}  {bucket}")

    # --- Skill frequency ---
    skill_counter = Counter()
    for c in candidates:
        for s in c.get("skills", []):
            skill_counter[s["name"]] += 1
    print("\n=== Top 30 Skills (by frequency) ===")
    for skill, count in skill_counter.most_common(30):
        print(f"  {count:4d}  {skill}")

    # --- Open to work ---
    open_to_work = sum(1 for c in candidates if c["redrob_signals"].get("open_to_work_flag"))
    print(f"\n=== Behavioral Signals ===")
    print(f"  Open to work: {open_to_work}/{len(candidates)}")

    # --- Response rate distribution ---
    rr_values = [c["redrob_signals"].get("recruiter_response_rate", 0) for c in candidates]
    avg_rr = sum(rr_values) / len(rr_values)
    print(f"  Avg recruiter response rate: {avg_rr:.2f}")

    # --- Potential honeypots in sample ---
    print("\n=== Potential Honeypots (expert skill + 0 duration) ===")
    for c in candidates:
        skills = c.get("skills", [])
        expert_zero = [s["name"] for s in skills if s.get("proficiency") == "expert" and s.get("duration_months", 1) == 0]
        if len(expert_zero) >= 2:
            print(f"  {c['candidate_id']}: {expert_zero}")

    # --- Run rank.py scoring on sample and show top 20 ---
    print("\n=== Quick rank preview (import rank module) ===")
    try:
        import sys
        sys.path.insert(0, str(Path(__file__).parent))
        import rank as ranker
        import heapq

        heap = []
        honeypots_found = []
        for c in candidates:
            if ranker.detect_honeypot(c):
                honeypots_found.append(c["candidate_id"])
                continue
            score, scores = ranker.score_candidate(c)
            heapq.heappush(heap, (-score, c["candidate_id"], scores, c))

        top20 = sorted(heap)[:20]
        print(f"\nHoneypots detected in sample: {honeypots_found or 'none'}")
        print("\nTop 20 candidates:")
        print(f"  {'Rank':<5} {'ID':<15} {'Title':<35} {'Score':>6} {'Career':>6} {'Skills':>6} {'Mult':>5}")
        print("  " + "-" * 90)
        for i, (neg_score, cid, scores, c) in enumerate(top20, 1):
            title = c["profile"]["current_title"][:33]
            print(f"  #{i:<4} {cid:<15} {title:<35} {-neg_score:>6.3f} "
                  f"{scores['career']:>6.2f} {scores['skills']:>6.2f} {scores['b_mult']:>5.2f}")
    except Exception as e:
        print(f"  (Could not run ranker: {e})")


if __name__ == "__main__":
    main()
