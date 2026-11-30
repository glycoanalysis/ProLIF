"""Collect PDB entry sets from the RCSB Search API (lectins and glycoproteins)."""

import json
import random
import sys
import urllib.request

URL = "https://search.rcsb.org/rcsbsearch/v2/query"


def q(nodes, rows=10000):
    body = {
        "query": {"type": "group", "logical_operator": "and", "nodes": nodes},
        "return_type": "entry",
        "request_options": {"paginate": {"start": 0, "rows": rows}},
    }
    req = urllib.request.Request(
        URL, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req) as r:
        return [x["identifier"] for x in json.load(r)["result_set"]]


def t(attr, op, val, neg=False):
    p = {"attribute": attr, "operator": op, "value": val}
    if neg:
        p["negation"] = True
    return {"type": "terminal", "service": "text", "parameters": p}


xray = t("exptl.method", "exact_match", "X-RAY DIFFRACTION")
lectins = q(
    [
        xray,
        t("rcsb_entry_info.resolution_combined", "less_or_equal", 2.0),
        t("struct_keywords.pdbx_keywords", "contains_phrase", "SUGAR BINDING PROTEIN"),
        t("rcsb_entry_info.deposited_atom_count", "less_or_equal", 20000),
    ]
)
glyco = q(
    [
        xray,
        t("rcsb_entry_info.resolution_combined", "less_or_equal", 2.5),
        t("rcsb_entry_info.branched_entity_count", "greater_or_equal", 1),
        t(
            "struct_keywords.pdbx_keywords",
            "contains_phrase",
            "SUGAR BINDING PROTEIN",
            neg=True,
        ),
        t("rcsb_entry_info.deposited_atom_count", "less_or_equal", 20000),
    ]
)
random.seed(20261130)
out = {
    "lectins_total": len(lectins),
    "glyco_total": len(glyco),
    "lectins": sorted(random.sample(lectins, int(sys.argv[1]))),
    "glycoproteins": sorted(random.sample(glyco, int(sys.argv[2]))),
}
json.dump(out, open("sets.json", "w"), indent=1)
print(out["lectins_total"], out["glyco_total"])
