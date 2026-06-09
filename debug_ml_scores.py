import json, sys
sys.path.insert(0, r'C:\Users\dablo\Desktop\hack2skill\ranker')
import rank as ranker

results = []
with open(r'C:\Users\dablo\Desktop\hack2skill\India_runs_data_and_ai_challenge\candidates.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        if not line.strip():
            continue
        c = json.loads(line)
        title = c['profile']['current_title'].lower()
        if any(t in title for t in ['ml engineer', 'machine learning', 'ai engineer', 'nlp engineer', 'senior data scientist', 'recommendation systems', 'search engineer']):
            score, scores = ranker.score_candidate(c)
            results.append((score, c['candidate_id'], c['profile']['current_title'], scores))

results.sort(reverse=True)
print(f'ML-relevant candidates scored: {len(results)}')
print()
print('Top 30 ML engineers by score:')
print(f"{'ID':<15} {'Title':<40} {'Score':>6} {'Career':>6} {'Skills':>6} {'Mult':>5}")
print('-'*80)
for i, (score, cid, title, scores) in enumerate(results[:30], 1):
    print(f"{cid:<15} {title[:38]:<40} {score:>6.3f} {scores['career']:>6.2f} {scores['skills']:>6.2f} {scores['b_mult']:>5.2f}")

print()
print('Bottom 5 (worst ML engineers):')
for score, cid, title, scores in results[-5:]:
    print(f"{cid:<15} {title[:38]:<40} {score:>6.3f} career={scores['career']:.2f} skills={scores['skills']:.2f} mult={scores['b_mult']:.2f}")
