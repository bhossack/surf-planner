"""Demo: fetch the live 7-day forecast for Petten, score the next daylight hours
with the fine-tuned model, and print the structured verdicts."""
import os

import requests
import tinker

from eval_judge import generate, make_sampler
from train_tinker import BASE_MODEL, TINKER_BASE_URL

LAT, LON = 52.77, 4.66

def fetch_forecast():
    params = {
        "latitude": LAT, "longitude": LON, "timezone": "Europe/Amsterdam",
        "wind_speed_unit": "ms", "forecast_days": 7,
        "hourly": "wind_speed_10m,wind_direction_10m",
    }
    marine = requests.get(
        "https://marine-api.open-meteo.com/v1/marine",
        params={**params, "hourly": "wave_height,swell_wave_height,swell_wave_period,swell_wave_direction"},
    ).json()["hourly"]
    weather = requests.get("https://api.open-meteo.com/v1/forecast", params=params).json()["hourly"]
    rows = []
    for i, t in enumerate(marine["time"]):
        rows.append({"time": t, **{k: v[i] for k, v in marine.items() if k != "time"},
                     **{"wx_" + k: v[i] for k, v in weather.items() if k != "time"}})
    return rows

def main():
    service = tinker.ServiceClient(base_url=TINKER_BASE_URL, api_key=os.environ["TINKER_API_KEY"])
    training = service.create_lora_training_client(base_model=BASE_MODEL)
    tokenizer = training.get_tokenizer()
    with open("checkpoint_url.txt") as f:
        ckpt = f.read().strip()
    sampler = make_sampler(service, tokenizer, model_path=ckpt)

    from data.build_dataset import make_input, score_record  # reuse the formatting/heuristic
    rows = [r for r in fetch_forecast() if 7 <= int(r["time"][11:13]) <= 20][:12]
    for i, r in enumerate(rows):
        window = [(rows[j]["time"][11:16], score_record(rows[j])[0]) for j in range(i, min(i + 6, len(rows)))]
        inp, _ = make_input(r, window)
        out = generate(sampler, tokenizer, inp)
        print(f"\n{inp}\n-> {out}")

if __name__ == "__main__":
    main()
