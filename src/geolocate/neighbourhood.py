"""Opt-in neighbourhood-level areas for groups whose views agree closely.

The collection tools report city level (0.1 degree, ~10 km) by default. This
module adds, only on request (`geolocate-bulk --detail neighbourhood`, or
`geolocate-area out/` on an existing geolocate-collection output), an area of
about 1-3 km for a group, but only when the evidence supports it:

- the group already has a "high" city-level guess (two views, or a view and
  the document text, agree),
- at least two *different* views (sets of near-identical photos count once)
  each point, on their own, to a spot within `agree_km` of the joint guess
  when the photos are fused at a 1 km scale instead of 25 km,
- that joint 1 km guess holds at least `min_confidence` of the evidence, and
  lies inside the city-level guess's 25 km circle.

It is reported as an area, never a point or an address: the centre is rounded
to 0.01 degree (~1.1 km) and the area's size is at least 2 km across. The text
clues are left out here, because a place name in a document only says which
city, not which part of it.

Why this is cautious: on the benchmarks the models land within 1 km for only
~0-16% of photos, and views of the same house share the same model's mistakes,
so agreement is weaker evidence than it looks. Treat an area as a lead to
check, not a finding. Exact-property or address pinpointing is deliberately
not part of the tool.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .same_place import Evidence, FuseSettings, cross_km, fuse

DECIMALS = 2  # ~1.1 km


@dataclass(frozen=True)
class AreaSettings:
    radius_km: float = 1.0  # fusion scale: candidate points this close count as the same spot
    agree_km: float = 2.0  # a view agrees when its own best spot is this close to the joint guess
    min_views: int = 2
    min_confidence: float = 0.3
    max_from_city_km: float = 25.0
    min_across_km: float = 2.0


def neighbourhood(views: list[Evidence], city: tuple[float, float] | None = None,
                  s: AreaSettings = AreaSettings()) -> dict | None:
    """An area for one group from its views' pooled evidence, or None if the views
    don't agree closely enough."""
    if len(views) < s.min_views:
        return None
    fs = FuseSettings(radius_km=s.radius_km, broad_km=25.0, broad_weight=0.1)
    points, _, sup, picks = fuse(views, fs, top_k=1)
    best, conf = picks[0]
    own = [int(np.argmax(row)) for row in sup]
    d = cross_km(points[own], points[[best]])[:, 0]
    agreeing = d <= s.agree_km
    if agreeing.sum() < s.min_views or conf < s.min_confidence:
        return None
    lat, lon = float(points[best, 0]), float(points[best, 1])
    if city is not None and cross_km(np.array([[lat, lon]]), np.array([city]))[0, 0] > s.max_from_city_km:
        return None
    across = max(s.min_across_km, 2 * float(d[agreeing].max()))
    return {"lat": round(lat, DECIMALS), "lon": round(lon, DECIMALS), "across_km": round(across, 1),
            "views_agreeing": int(agreeing.sum()), "views": len(views), "confidence": round(conf, 3)}


def add_areas(out, method: str = "auto", s: AreaSettings = AreaSettings(), log=print) -> list[dict]:
    """Add an "area" to groups in out/groups.json where the views agree, and a section to report.md.

    Uses only what the collection run cached (masked-photo evidence, groups), so no
    model runs here."""
    from .collection import photo_evidence, pool

    out = Path(out)
    groups = json.loads((out / "groups.json").read_text(encoding="utf-8"))
    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    ids_needed = {pid for g in groups for pid in g["photos"]}
    m = {**m, "photos": [p for p in m["photos"] if p["id"] in ids_needed]}
    evidence = photo_evidence(m, out, method, log)
    found = []
    for g in groups:
        g.pop("area", None)
        loc = g.get("location")
        if not loc or loc["label"] != "high":
            continue
        views = [pool([evidence[pid] for pid in v["photos"]]) for v in loc["per_view"]]
        area = neighbourhood(views, (loc["lat"], loc["lon"]), s)
        if area:
            g["area"] = area
            found.append(g)
    (out / "groups.json").write_text(json.dumps(groups, indent=1, ensure_ascii=False), encoding="utf-8")
    lines = ["", "## Neighbourhood areas (opt-in, experimental)", ""]
    if found:
        lines += ["| Group | Area centre (rounded) | About this wide | Views that agree | Share of evidence |",
                  "|---|---|---|---|---|"]
        lines += [f"| {g['id']} | {g['area']['lat']}, {g['area']['lon']} | {g['area']['across_km']} km | "
                  f"{g['area']['views_agreeing']} of {g['area']['views']} | {g['area']['confidence']:.0%} |" for g in found]
    else:
        lines.append("No group had two or more views agreeing within about 2 km, so everything stays at city level.")
    lines += ["", "An area is given only where a group's city guess is high and at least two different views point "
              "to the same ~1 km spot on their own. It is a lead to check, not a finding: views of one place share "
              "the model's mistakes. Never a point or an address."]
    report = out / "report.md"
    text = report.read_text(encoding="utf-8").split("\n## Neighbourhood areas")[0].rstrip("\n") + "\n"
    report.write_text(text + "\n".join(lines) + "\n", encoding="utf-8")
    log(f"Neighbourhood areas: {len(found)} of {len(groups)} groups")
    return found


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Add opt-in neighbourhood areas (~1-3 km) to a geolocate-collection "
                                 "output where several views of a place agree.")
    ap.add_argument("out", help="output folder of geolocate-collection or geolocate-bulk")
    ap.add_argument("--method", default="auto", choices=["auto", "mp16"], help="the method the collection ran with")
    args = ap.parse_args(argv)
    add_areas(args.out, args.method)


if __name__ == "__main__":
    main()
