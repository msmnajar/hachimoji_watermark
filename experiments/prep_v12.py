"""Revision 12 image preparation on the laptop (numpy + PIL only). Same conversion as prep_v10.py
(NIH: gray level, LANCZOS resize to 512x512 -> PNG), with two changes: every file is written to a temporary
name and renamed only when complete (no partial files after a timeout), and the script stops cleanly after
<budget_s> seconds so that it can be called repeatedly (resumable; existing complete files are skipped).
Usage: python3 prep_v12.py <datasets_root> <out_dir> <budget_s> <list> [<list> ...]"""
import os
import sys
import time

if __name__ == "__main__":
    from PIL import Image
    root, out, budget = sys.argv[1], sys.argv[2], float(sys.argv[3])
    t0 = time.time(); done = made = 0; total = 0
    for lst in sys.argv[4:]:
        rels = [l.strip() for l in open(lst) if l.strip()]
        total += len(rels)
        for rel in rels:
            name = os.path.basename(rel).rsplit(".", 1)[0] + ".png"
            o = os.path.join(out, "nih", name)
            if os.path.exists(o):
                done += 1; continue
            if time.time() - t0 > budget:
                continue
            os.makedirs(os.path.dirname(o), exist_ok=True)
            img = Image.open(os.path.join(root, rel)).convert("L").resize((512, 512), Image.LANCZOS)
            tmp = o + ".part"
            img.save(tmp, format="PNG")
            os.replace(tmp, o)
            done += 1; made += 1
    print(f"made {made}, complete {done}/{total}, {time.time() - t0:.0f}s")
