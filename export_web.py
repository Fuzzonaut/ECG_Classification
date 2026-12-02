"""Build the in-browser demo (web/): ONNX model + preprocessing constants + sample ECGs.

Usage:
    python export_web.py

Writes:
    web/ecg_model.onnx    the 1D-CNN (inputs: ecg (N, 12, 1000) lead-normalised, tabular (N, 8) scaled)
    web/model_meta.json   label names/descriptions, lead and metadata scaling, median height
    web/samples.json      the 8 demo ECGs (100 Hz, mV) with metadata, true labels and the PyTorch
                          reference probabilities (the page checks itself against them)
    web/resample_ref.json scipy.signal.resample_poly reference outputs for the browser port
web/index.html is hand-written and runs everything with onnxruntime-web; no server-side Python.
"""

import json
import os

import numpy as np
import torch
from scipy.signal import resample_poly

from ptbxl.inference import ECGPredictor

OUT = "web"


def main():
    os.makedirs(OUT, exist_ok=True)
    predictor = ECGPredictor("model")
    model = predictor.model.eval()

    example = (torch.zeros(1, 12, 1000), torch.zeros(1, 8))
    torch.onnx.export(model, example, os.path.join(OUT, "ecg_model.onnx"), input_names=["ecg", "tabular"],
                      output_names=["probabilities"], opset_version=17, dynamo=False,
                      dynamic_axes={"ecg": {0: "n"}, "tabular": {0: "n"}, "probabilities": {0: "n"}})

    meta = {
        "label_names": predictor.label_names,
        "labels": {c: predictor.label_info.get(c, {}) for c in predictor.label_names},
        "lead_names": ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"],
        "lead_mean": predictor.lead_mean.tolist(), "lead_std": predictor.lead_std.tolist(),
        "feature_names": predictor.feature_names,
        "scaler_mean": predictor.scaler_mean.tolist(), "scaler_scale": predictor.scaler_scale.tolist(),
        "median_height": predictor.stats["median_height"],
    }
    with open(os.path.join(OUT, "model_meta.json"), "w") as f:
        json.dump(meta, f)

    with open("samples/samples.json") as f:
        samples = json.load(f)
    out = []
    for s in samples:
        signal = predictor.read_record(os.path.join("samples", s["record"]))
        extra = s["extra_beats"] if s["extra_beats"] in ("SVES", "VES", "SVES+VES") else None
        meta_in = dict(age=s["age"], sex=s["sex"], height=s["height"], weight=s["weight"],
                       pacemaker=s["pacemaker"], extra_beats=extra)
        reference = {r["code"]: r["probability"] for r in predictor.predict(signal, **meta_in)}
        out.append({**s, "extra_beats": extra, "signal": np.round(signal.T, 4).tolist(),
                    "reference": [reference[c] for c in predictor.label_names],
                    "tabular_scaled": predictor.encode_metadata(**meta_in)[0].tolist()})
    with open(os.path.join(OUT, "samples.json"), "w") as f:
        json.dump(out, f, separators=(",", ":"))

    # Reference outputs to check the JavaScript port of resample_poly (used for uploads not at 100 Hz).
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(size=1300)).round(4)
    refs = {str(fs): resample_poly(x, 100, fs).tolist() for fs in (500, 250, 360, 1000, 257)}
    with open(os.path.join(OUT, "resample_ref.json"), "w") as f:
        json.dump({"x": x.tolist(), "out": refs}, f)

    import onnxruntime as ort
    session = ort.InferenceSession(os.path.join(OUT, "ecg_model.onnx"), providers=["CPUExecutionProvider"])
    worst = 0.0
    for s in out:
        ecg = ((np.asarray(s["signal"]).T - predictor.lead_mean) / predictor.lead_std).T[None].astype(np.float32)
        probs = session.run(None, {"ecg": ecg, "tabular": np.asarray([s["tabular_scaled"]], np.float32)})[0][0]
        worst = max(worst, float(np.abs(probs - np.asarray(s["reference"])).max()))
    print(f"Wrote {OUT}/ ({len(out)} samples). ONNX vs PyTorch max difference: {worst:.2e}")


if __name__ == "__main__":
    main()
