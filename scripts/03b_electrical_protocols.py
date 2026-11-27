"""Per-record electrical protocol outputs across validation splits.

Saves, for each record and electrical protocol (record5 OOF, lomo_<held>, full):
predicted (Cd, Cg, Vb, Vs, kp), forward power, duty, power-weighted gap voltage and
pulse count, and reports pooled and per-material power metrics.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ntp_drm_v2 import dataio as D
from ntp_drm_v2 import electrical as E

import importlib.util
spec = importlib.util.spec_from_file_location("s03", Path(__file__).with_name("03_chemistry_model.py"))
s03 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s03)

OUT = D.RESULTS / "A3b_electrical_protocols"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    master = pd.read_csv(D.PROCESSED / "master_electrical_168.csv")
    t = s03.build_elec_table(master)
    checks: dict = {}
    t, versions = s03.electrical_versions(master, checks)
    rows, metrics = [], []
    for protocol, params in versions.items():
        wf = s03.waveform_features(t, params)
        wf["protocol"] = protocol
        wf["observed_power_w"] = master["power_W"].to_numpy()
        rows.append(wf)
        ok = wf.dropna(subset=["power_w"])
        metrics.append({"protocol": protocol, "scope": "all", **E.parity_metrics(ok["observed_power_w"], ok["power_w"])})
        for mat in ["Quartz", "Alumina", "PTFE"]:
            sub = ok[ok["record_id"].isin(t.loc[t["material"] == mat, "record_id"])]
            metrics.append({"protocol": protocol, "scope": f"|{mat}",
                            **E.parity_metrics(sub["observed_power_w"], sub["power_w"])})
        print(protocol, "done", flush=True)
    frame = pd.concat(rows)
    frame.to_csv(OUT / "electrical_protocol_features.csv", index=False)
    pd.DataFrame(metrics).to_csv(OUT / "power_metrics.csv", index=False)
    print(pd.DataFrame(metrics).to_string(index=False))


if __name__ == "__main__":
    main()
