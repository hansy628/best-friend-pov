"""Compare several walks on one page.

    python scripts/compare_walks.py data/raw/outdoortest3 data/raw/outdoortest5 \
        data/raw/outdoortest8 data/raw/outdoortest9 data/raw/outdoortest10 \
        data/raw/outdoortest11
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from canine_sense.report import compare

ap = argparse.ArgumentParser()
ap.add_argument("bases", nargs="+")
ap.add_argument("--out", default="data/out/walks_compared.html")
ap.add_argument("--title", default="Walks compared")
a = ap.parse_args()
path, df = compare.build(a.bases, a.out, a.title)
print(df.to_string(index=False))
print("\n->", path)
