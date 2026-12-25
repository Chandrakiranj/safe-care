"""Pre-fill a run's resume file with already-computed records (no API calls).

Usage: python seed_resume.py results/test_gpt54mini_100q.pkl results/test_gpt54mini_186q.pkl
Then run run_experiment.py with --save <second file>; it resumes and computes only the new cases.
"""
import os, pickle, sys
src, dst = sys.argv[1], sys.argv[2]
part = dst + ".partial"
if os.path.exists(dst) or os.path.exists(part):
    sys.exit(f"{dst} or its .partial already exists - not overwriting.")
cases, records = pickle.load(open(src, "rb"))
done = {r.case_id: r for r in records}
pickle.dump(done, open(part, "wb"))
print(f"seeded {part} with {len(done)} finished cases from {src}")
