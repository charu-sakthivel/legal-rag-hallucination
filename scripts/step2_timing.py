"""Step 2 timing (DEV only): gemma3:4b on 12 dev pairs (6 clause-present, 6 absent), k=5.

These pairs are only for timing and checking the output format. They are not an evaluation.
Output: results/step2_timing.json
"""

import json
import random
import time
from pathlib import Path

from legal_rag import research as R
from legal_rag.generate import GEN_MODEL, OPTIONS, build_prompt, generate, retrieve

K = 5
dev = set(R.load_split()["dev"])
pairs = [p for p in R.load_cuad() if p["title"] in dev]
rng = random.Random(7)
sample = rng.sample([p for p in pairs if p["present"]], 6) + rng.sample([p for p in pairs if not p["present"]], 6)

warm = generate("Reply with JSON only: {\"found\": false, \"answer\": \"\", \"quote\": \"\"}")
print(f"warm-up: load {warm['load_s']:.1f}s total {warm['total_s']:.1f}s")

out = []
t0 = time.time()
for p in sample:
    r = generate(build_prompt(p, retrieve(p, K)))
    out.append({"id": p["id"], "clause": p["clause"], "present": p["present"], **r})
    print(f"{'P' if p['present'] else 'A'} {p['clause'][:28]:28s} in={r['prompt_tokens']:5d} "
          f"out={r['output_tokens']:4d} prompt={r['prompt_s']:.1f}s gen={r['gen_s']:.1f}s "
          f"total={r['total_s']:.1f}s parsed={r['parsed'] is not None} "
          f"found={(r['parsed'] or {}).get('found')}")
wall = time.time() - t0
print(f"wall {wall:.0f}s for {len(sample)} calls = {wall / len(sample):.1f}s/call")
Path("results/step2_timing.json").write_text(json.dumps(
    {"model": GEN_MODEL, "options": OPTIONS, "k": K, "wall_s": wall, "calls": out}, indent=1))
