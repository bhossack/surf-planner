"""Turn raw hourly Open-Meteo records into (input text, target JSON) examples using a
transparent heuristic that encodes North Sea surf knowledge.

Petten's beach faces ~NW, so offshore (grooming) wind blows from land: roughly S-SW-W (150-300 deg).
Onshore wind from the sea (330-90 deg) makes it messy.
"""
import json
import math
import os
import random

random.seed(42)
HERE = os.path.dirname(__file__)
SRC = os.path.join(HERE, "petten_hourly.json")
TRAIN_OUT = os.path.join(HERE, "train.jsonl")
EVAL_OUT = os.path.join(HERE, "eval.jsonl")

def deg_name(d):
    names = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
             "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    return names[int((d + 11.25) // 22.5) % 16]

def wind_quality(speed_ms, dir_deg):
    """0..1 offshore-ness: 1 = perfect offshore, 0 = strong onshore."""
    # angular distance from offshore sector center (225 deg = SW, dead offshore for a NW-facing beach)
    diff = abs((dir_deg - 225 + 180) % 360 - 180)
    offshore = math.cos(math.radians(diff))          # 1 at 225deg, -1 at 45deg (onshore)
    speed_factor = max(0.0, 1.0 - speed_ms / 12.0)   # >12 m/s is too windy regardless
    return max(0.0, min(1.0, (offshore + 1) / 2 * speed_factor))

def score_record(r):
    swell_h = r.get("swell_wave_height") or 0.0
    period = r.get("swell_wave_period") or 0.0
    wind_speed = r.get("wx_wind_speed_10m") or 0.0
    wind_dir = r.get("wx_wind_direction_10m") or 0.0

    # swell component: ideal 1.0-2.5 m, longer period better
    if swell_h < 0.3:
        swell_score = 0.1
    else:
        height_score = 1.0 if 1.0 <= swell_h <= 2.5 else max(0.2, 1.0 - abs(swell_h - 1.75) / 2.0)
        period_score = min(1.0, period / 12.0)
        swell_score = 0.6 * height_score + 0.4 * period_score
    wind_score = wind_quality(wind_speed, wind_dir)
    score = round(6.5 * swell_score + 3.5 * wind_score, 1)
    score = max(0.0, min(10.0, score))
    verdict = "good" if score >= 7 else "ok" if score >= 4.5 else "poor"
    return score, verdict, swell_h, period, wind_speed, wind_dir

def make_input(r, window_scores):
    score, verdict, swell_h, period, wind_speed, wind_dir = score_record(r)
    t = r["time"]
    best = max(window_scores, key=lambda w: w[1]) if window_scores else (t[11:16], score)
    hh = int(t[11:13])
    end_h = (int(best[0][:2]) + 3) % 24
    return (
        f"Petten aan Zee surf check - {t[:10]} {t[11:16]} CEST. "
        f"Swell: {swell_h:.1f} m at {period:.0f} s from {deg_name(r.get('swell_wave_direction') or 0)}. "
        f"Wind: {wind_speed:.1f} m/s from {deg_name(wind_dir)} ({wind_dir:.0f} deg). "
        f"Combined wave height: {(r.get('wave_height') or 0):.1f} m. "
        f"Question: is this good surf, and when is the best window in the next hours (now {hh:02d}:00)?"
    ), (f"{best[0][:2]}:00", f"{end_h:02d}:00")

def make_output(r, window):
    score, verdict, swell_h, period, wind_speed, wind_dir = score_record(r)
    reasons, warnings = [], []
    if swell_h >= 0.8:
        reasons.append(f"Solid {swell_h:.1f} m swell at {period:.0f} s period")
    else:
        warnings.append(f"Small swell ({swell_h:.1f} m) - weak waves")
    if period >= 8:
        reasons.append("Long-period groundswell packs more power")
    wq = wind_quality(wind_speed, wind_dir)
    if wq >= 0.6 and wind_speed <= 8:
        reasons.append(f"Offshore/grooming wind ({wind_speed:.1f} m/s from {deg_name(wind_dir)})")
    elif wq < 0.3:
        warnings.append(f"Onshore wind ({wind_speed:.1f} m/s from {deg_name(wind_dir)}) - messy surface")
    if wind_speed > 10:
        warnings.append(f"Very windy ({wind_speed:.1f} m/s) - challenging conditions")
    if not reasons:
        reasons.append("Marginal conditions overall")
    return json.dumps({
        "score": score,
        "verdict": verdict,
        "best_window": f"{window[0]}-{window[1]}",
        "reasons": reasons[:3],
        "warnings": warnings[:2],
    }, ensure_ascii=False)

def main():
    with open(SRC, encoding="utf-8") as f:
        rows = json.load(f)
    # daylight hours only; eval = last 5 days (no leakage across days)
    rows = [r for r in rows if 7 <= int(r["time"][11:13]) <= 20]
    rows.sort(key=lambda r: r["time"])
    days = sorted({r["time"][:10] for r in rows})
    eval_days = set(days[-5:])
    examples = []
    for i, r in enumerate(rows):
        window_scores = [(rows[j]["time"][11:16], score_record(rows[j])[0])
                         for j in range(i, min(i + 6, len(rows)))
                         if rows[j]["time"][:10] == r["time"][:10]]
        inp, window = make_input(r, window_scores)
        examples.append({
            "input": inp,
            "output": make_output(r, window),
            "day": r["time"][:10],
        })
    random.shuffle(examples)
    train = [e for e in examples if e["day"] not in eval_days][:320]
    ev = [e for e in examples if e["day"] in eval_days][:24]
    for path, data in [(TRAIN_OUT, train), (EVAL_OUT, ev)]:
        with open(path, "w", encoding="utf-8") as f:
            for e in data:
                f.write(json.dumps({"input": e["input"], "output": e["output"]}, ensure_ascii=False) + "\n")
        print(f"wrote {path} ({len(data)} examples)")

if __name__ == "__main__":
    main()
