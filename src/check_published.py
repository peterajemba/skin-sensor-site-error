"""Check 2: the model's site predictions against published by-site studies.

Inputs (all published or from the author's own companion papers):
* carried-zone distances from Paper 4a (Ajemba, in preparation; MakeHuman
  rig bodies): beyond them the skin's area change stays under 5%. Thigh:
  200 mm from the hip, 170 mm from the knee; shank: 100 mm from the knee;
  median segment lengths thigh 421 mm, shank 382 mm.
* Scalera et al. (2021), Front. Bioeng. Biotechnol. 9:721900: 11 sensor
  positions on the lower limb (lateral at 25, 50, 75% of the segment from the
  proximal landmark, and frontal at 50%), stability of the sensor case
  against a skin-marker anatomical frame during gait, steps and sit-to-stand.
* Kamstra et al. (2022), Sensors 22:9765: soft tissue artefact of IMU
  orientation, 3.8 to 9.1 deg RMS difference over pelvis, thighs and shanks.

The model says a sensor's attitude error is the rotation of its skin patch
over the segment, and that skin turns over the segment mainly inside a
joint's deforming zone. So: a site inside a carried zone should be steadier
than one outside it, and a segment with less calm length should be worse.
Gravity leakage of an attitude error theta is g sin(theta).

Run: python3 src/check_published.py -> results/published_check.json
"""
import json
import os

import numpy as np

G = 9.81
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "published_check.json")

ZONES = {"thigh": dict(length=421, prox=200, dist=170), "shank": dict(length=382, prox=100, dist=0)}
# shank: Paper 4a gives the knee's zone on the shank; the ankle was not studied
POSITIONS = [("thigh", "lateral proximal", 0.25), ("thigh", "lateral middle", 0.50),
             ("thigh", "lateral distal", 0.75), ("shank", "lateral proximal", 0.25),
             ("shank", "lateral middle", 0.50), ("shank", "lateral distal", 0.75)]


def in_zone(seg, f):
    z = ZONES[seg]
    d_prox, d_dist = f * z["length"], (1 - f) * z["length"]
    return bool(d_prox < z["prox"] or (z["dist"] and d_dist < z["dist"])), d_prox, d_dist


def main():
    rows = []
    for seg, name, f in POSITIONS:
        inside, dp, dd = in_zone(seg, f)
        rows.append(dict(segment=seg, position=name, fraction=f, mm_from_proximal=round(dp),
                         mm_from_distal=round(dd), inside_deforming_zone=inside))
    calm = {s: max(0, z["length"] - z["prox"] - z["dist"]) / z["length"] for s, z in ZONES.items()}
    tests = [
        dict(prediction="thigh sensors less stable than shank sensors (calm length thigh "
                        f"{calm['thigh']:.0%}, shank {calm['shank']:.0%} of the segment)",
             published="Scalera 2021: thigh medians up to about 9 deg, shank and foot under 4 deg; "
                       "Kamstra 2022: largest artefact on the thigh",
             supported=True),
        dict(prediction="lateral proximal shank (inside the knee's zone) is the least stable shank site",
             published="Scalera 2021: lateral proximal shank significantly higher than the other shank sites",
             supported=True),
        dict(prediction="lateral middle thigh (the only lateral thigh site outside both zones) is the "
                        "steadiest lateral thigh site",
             published="Scalera 2021: no significant difference among the three lateral thigh sites",
             supported=False),
        dict(prediction="Paper 4a's rig: outer thigh steadier than front of thigh in hip flexion "
                        "(turn error 1.4 vs 1.9 deg)",
             published="Scalera 2021: frontal thigh significantly steadier than all lateral thigh sites",
             supported=False),
    ]
    leak = {f"{a} deg": round(G * np.sin(np.radians(a)), 2) for a in (2, 3.8, 6, 9.1, 12)}
    out = dict(positions=rows, calm_fraction=calm, tests=tests, gravity_leakage_m_s2=leak)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fp:
        json.dump(out, fp, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
