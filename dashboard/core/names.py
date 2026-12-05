"""Short camera names for dropdowns and titles.

cctv_info.location_en describes where the camera hangs ("Footbridge in front of Makro on
Narathiwas Road"). short_name keeps the place only ("Makro, Narathiwas Rd").
"""
import re

# what the camera is mounted on / how it relates to the place: not part of the place
_MOUNT = r"(?:the\s+)?(?:footbridge|central barrier|traffic lights|flyover|directional sign)"
_REL = r"(?:near|in front of|opposite|entrance to|to|below/under|under)"
_LEAD = re.compile(rf"^(?:{_MOUNT}\s+)?(?:{_REL}\s+)+", re.IGNORECASE)
_CUT = re.compile(r"\s+(?:near|entrance to)\s+.*$|\s*\(.*?\)|:.*$|,\s*branch.*$", re.IGNORECASE)
_COMPANY = re.compile(r"\s+public company limited", re.IGNORECASE)
_GENERIC = {"the police box", "police box", "the overpass", "overpass"}


def _road(text: str) -> str:
    return re.sub(r"\bRoad\b", "Rd", text.strip())


def short_name(name) -> str:
    """Place-only version of a camera location; unknown shapes are returned tidied."""
    if not isinstance(name, str) or not name.strip():
        return ""
    s = re.sub(r"\s+", " ", name).strip()
    s = re.sub(r"^\d+/\d+\s+", "", s)             # "17/5000 Ratchada-…" (copy-paste noise)
    s = re.sub(r"^TF-[A-Z]+-\d+-", "", s)         # Thai fallback names: "TF-KS-01-วงเวียนใหญ่"
    s = re.sub(r"\b(Intersection)(\s+\1)+", r"\1", s, flags=re.IGNORECASE)
    place, sep, road = s.rpartition(" on ")
    if not sep:                                   # "…, Krung Kasem Road" or no road at all
        place, sep, road = s.partition(", ")
    place = _LEAD.sub("", _COMPANY.sub("", place))
    place = re.sub(r"^(?:the\s+)?police box and\s+", "", place, flags=re.IGNORECASE)
    place = re.sub(r"^the\s+", "", _CUT.sub("", place).strip(), flags=re.IGNORECASE)
    place = place.replace("bangkokbank", "Bangkok Bank")
    if place.isupper() and len(place) > 5:  # "PHYATHAI HOSPITAL 2", but keep "PTT"
        place = place.title()
    road = _road(_CUT.sub("", road)) if sep else ""
    if not place or place.lower() in _GENERIC:
        return road or _road(s)
    return f"{place}, {road}" if road else _road(place)
