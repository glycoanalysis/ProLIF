import json
import sys
from collections import Counter

R = json.load(open(sys.argv[1]))
ok = [r for r in R if r["status"] == "ok"]
withsug = [r for r in R if r["saccharide_codes"]]
print(f"entries {len(R)}; with saccharide (CCD) {len(withsug)}; read ok {len(ok)}")
print(
    "not read:",
    [
        (r["pdb"], r["status"][:70], r["saccharide_codes"])
        for r in withsug
        if r["status"] != "ok"
    ],
)
print("missed codes:", Counter(c for r in R for c in r["missed_codes"]).most_common())
bo = Counter()
for r in ok:
    bo.update(r["bond_orders"])
print(
    "bond orders:",
    dict(bo),
    "mismatch:",
    [m for r in ok for m in r["bond_mismatches"]][:10],
)
print("radicals:", [(r["pdb"], r["radicals"]) for r in ok if r["radicals"]])
gt = sum(r["glycosidic_links"]["total"] for r in ok)
gb = sum(r["glycosidic_links"]["bonded"] for r in ok)
print(
    "glycosidic LINK bonded:",
    gb,
    "/",
    gt,
    [
        (r["pdb"], r["glycosidic_links"])
        for r in ok
        if r["glycosidic_links"]["total"] != r["glycosidic_links"]["bonded"]
    ][:5],
)
lr = sum(r["attachments"]["link_records"] for r in ok)
fd = sum(r["attachments"]["found"] for r in ok)
tp = sum(r["attachments"]["true_positive"] for r in ok)
print(
    f"attachments: LINK={lr} found={fd} TP={tp} recall={tp / lr:.3f} precision={tp / fd:.3f}"
)
print(
    "missed:",
    [(r["pdb"], r["attachments"]["missed"]) for r in ok if r["attachments"]["missed"]],
)
ex = [(r["pdb"], e) for r in ok for e in r["attachments"]["extra"]]
print("extra:", len(ex))
[print("  ", x) for x in ex]
