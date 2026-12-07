"""Parse all raw ViewPort-LM local benchmark & 1M-context stress logs into structured measured JSON."""
import json, re
from pathlib import Path

RAW = Path(r"e:\ViewPort-LM\benchmarks\raw_logs")
OUT = Path(r"e:\ViewPort-LM\benchmarks\local_measured_results.json")

PROFILES = ["2gb", "3gb", "4gb", "5gb", "6gb", "8gb", "10gb", "12gb", "16gb", "16gb-turbo", "32gb-dual"]
STRESS_TIERS = ["3gb", "6gb", "8gb", "16gb", "32gb-dual"]


def read_any_text(path: Path) -> str:
    raw = path.read_bytes()
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16", errors="ignore")
    return raw.decode("utf-8", errors="ignore")


def parse_all():
    data = {"profiles": {}, "stress_1m": {}}
    # Also parse HW lines from master log if present, or directly from per-profile raw files
    for p in PROFILES:
        bf = RAW / f"bench_{p}.txt"
        if not bf.exists():
            continue
        txt = read_any_text(bf)
        decodes = [float(x) for x in re.findall(r"Decode:\s*\d+\s*tok\s*@\s*([\d\.]+)\s*tok/s", txt)]
        prefills = [float(x) for x in re.findall(r"Prefill:\s*\d+\s*tok\s*@\s*([\d\.]+)\s*tok/s", txt)]
        hit_m = re.search(r"Hit-Rate:\s*([\d\.]+)%", txt)
        alloc0_m = re.search(r"GPU\d+ CUDA Alloc:\s*([\d\.]+)\s*GB", txt)
        alloc1_m = re.search(r"GPU\d+ Alloc:\s*([\d\.]+)\s*GB", txt)
        ram_m = re.search(r"Process RAM:\s*([\d\.]+)\s*GB", txt)
        load_m = re.search(r"Loaded ALL 40 layers in\s*([\d\.]+)s", txt)
        entry = {
            "decode_tok_s_mean": round(sum(decodes) / len(decodes), 2) if decodes else 0.0,
            "decode_tok_s_peak": round(max(decodes), 2) if decodes else 0.0,
            "prefill_tok_s_mean": round(sum(prefills) / len(prefills), 2) if prefills else 0.0,
            "bim_hit_rate_pct": float(hit_m.group(1)) if hit_m else 100.0,
            "cuda_alloc_gb": round((float(alloc0_m.group(1)) if alloc0_m else 0.0) + (float(alloc1_m.group(1)) if alloc1_m else 0.0), 3),
            "process_ram_gb": float(ram_m.group(1)) if ram_m else 0.0,
            "load_s": float(load_m.group(1)) if load_m else 0.0,
        }
        pf = RAW / f"ppl_{p}.txt"
        if pf.exists():
            ptxt = read_any_text(pf)
            pm = re.search(r"PPL:\s*([\d\.]+)\s*\|\s*Next-Token Top-1 Acc:\s*([\d\.]+)%", ptxt)
            if pm:
                entry["bridge_ppl"] = float(pm.group(1))
                entry["bridge_top1_pct"] = float(pm.group(2))
        data["profiles"][p] = entry

    for tier in STRESS_TIERS:
        sf = RAW / f"stress1m_{tier}.txt"
        if not sf.exists():
            continue
        txt = read_any_text(sf)
        rows = []
        for line in txt.splitlines():
            if "STRESS_RESULT" not in line:
                continue
            row = {}
            for kv in line.split("|")[1:]:
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    row[k.strip()] = v.strip()
            rows.append(row)
        data["stress_1m"][tier] = rows

    OUT.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Parsed {len(data['profiles'])} profiles & {len(data['stress_1m'])} 1M-stress tiers -> {OUT}")


if __name__ == "__main__":
    parse_all()
