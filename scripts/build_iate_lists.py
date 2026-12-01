"""Real Dutch lists for VoxPopuli nl from IATE and the European Parliament's member list.

Sources (downloaded once, not redistributed):
- IATE, the EU's terminology database: a TBX export with nl and en, all domains, all term types, reliabilities and
  evaluations, downloaded on 2026-11-23 to `iate/IATE_export.tbx` in the data folder.
  Credit: "Download IATE, European Union, 2026". Reuse and derivative works are allowed with that credit.
- EP Open Data Portal (CC BY 4.0): all 5,268 members since 1979 (`/api/v2/meps`), in `ep_meps` in the data folder.

Lists (lowercase single words; the decoder adds case forms):
- iate_full: every Dutch IATE term that is one alphabetic word, outside wordfreq's Dutch top 5k, longer than 2
  letters, reliability 9 or 10 ("reliable" / "very reliable"), not superseded or deprecated. About 100k words.
- iate_ep: the same filter, limited to terms tagged with one of the parliament-like top-level domains below, plus
  every word of a member's given or family name that passes the same rarity filter. Most IATE terms carry only
  lower-level domain tags, so this list is small and covers less (see the stats this script prints).
Neither list is built from VoxPopuli's transcripts.

Writes `iate/lists.json` in the data folder. Run: python scripts/build_iate_lists.py
"""

from __future__ import annotations

import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from common import DATA as ROOT

TBX = ROOT / "iate" / "IATE_export.tbx"
OUT = ROOT / "iate" / "lists.json"
NS = "{urn:iso:std:iso:30042:ed-2}"
XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"
EP_DOMAINS = (
    "POLITICS", "EUROPEAN UNION", "LAW", "ECONOMICS", "SOCIAL QUESTIONS", "INTERNATIONAL RELATIONS", "FINANCE",
)  # fmt: skip
DROP_STATUS = ("supersededTerm-admn-sts", "deprecatedTerm-admn-sts")
_WORD = re.compile(r"[^\W\d_][\w'\-]*")


def nl_terms(path: Path = TBX):
    """Yield (term, top-level domains, reliability, status) for every Dutch term."""
    for _, el in ET.iterparse(path, events=("end",)):
        if el.tag != NS + "conceptEntry":
            continue
        dom = next((d.text or "" for d in el.findall(NS + "descrip") if d.get("type") == "subjectField"), "")
        tops = {d.strip() for d in dom.split(";") if d.strip() and d.strip().isupper()}
        for ls in el.findall(NS + "langSec"):
            if ls.get(XML_LANG) != "nl":
                continue
            for ts in ls.findall(NS + "termSec"):
                info = {x.get("type"): x.text for x in ts if x.get("type")}
                yield ((ts.findtext(NS + "term") or "").strip(), tops, info.get("reliabilityCode"),
                       info.get("administrativeStatus"))  # fmt: skip
        el.clear()


def main() -> None:
    from wordfreq import top_n_list

    top5k = set(top_n_list("nl", 5000))
    rare = lambda w: len(w) > 2 and w not in top5k
    full, ep = {}, {}
    n_terms = 0
    for term, tops, rel, status in nl_terms():
        n_terms += 1
        w = term.lower()
        if (
            " " in term
            or not term.isalpha()
            or not rare(w)
            or rel not in ("9", "10")
            or status in DROP_STATUS
        ):
            continue
        full.setdefault(w, None)
        if tops & set(EP_DOMAINS):
            ep.setdefault(w, None)
    people = []
    for f in sorted((ROOT / "ep_meps").glob("meps_*.json")):
        people += json.loads(f.read_text(encoding="utf-8"))["data"]
    names = {}
    for p in people:
        for w in _WORD.findall(f"{p.get('givenName', '')} {p.get('familyName', '')}".lower()):
            if rare(w) and w.isalpha():
                names.setdefault(w, None)
    lists = {"iate_full": list(full), "iate_ep": list(dict.fromkeys([*ep, *names]))}
    meta = {
        "iate_terms_nl": n_terms, "meps": len(people), "iate_ep_from_iate": len(ep), "iate_ep_from_names": len(names),
        "ep_domains": EP_DOMAINS, "credit": "Download IATE, European Union, 2026; EP Open Data Portal (CC BY 4.0)",
    }  # fmt: skip
    OUT.write_text(json.dumps({"meta": meta, "lists": lists}, ensure_ascii=False), encoding="utf-8")
    print(meta)
    print({k: len(v) for k, v in lists.items()})


if __name__ == "__main__":
    main()
