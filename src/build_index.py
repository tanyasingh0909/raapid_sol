"""Build the corpus index (PDF word layer + table facts) once: python src/build_index.py"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from store import build_store  # noqa: E402

if __name__ == '__main__':
    s = build_store()
    print(json.dumps({'index_build_time_s': round(s, 1)}))
