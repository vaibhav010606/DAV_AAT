"""Print the text outputs of a built notebook (figures shown as [figure])."""
import json, sys
from pathlib import Path
root = Path(__file__).resolve().parents[1]
limit = int(sys.argv[2]) if len(sys.argv) > 2 else 2500
nb = json.loads((root / "notebooks" / f"{sys.argv[1]}.ipynb").read_text(encoding="utf-8"))
for c in nb["cells"]:
    if c["cell_type"] != "code":
        continue
    for o in c["outputs"]:
        if o["output_type"] == "stream":
            print(o["text"][:limit])
        elif "image/png" in o["data"]:
            print("[figure]")
        else:
            print(o["data"]["text/plain"][:limit])
    print("-----")
