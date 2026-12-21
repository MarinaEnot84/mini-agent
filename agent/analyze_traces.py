"""
Анализ last_trace.json (или нескольких трасс):
    python -m agent.analyze_traces
    python -m agent.analyze_traces trace1.json trace2.json
"""
import json
import sys
import numpy as np
import pandas as pd


def load_trace(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def trace_to_rows(trace: dict) -> list[dict]:
    rows = []
    for i, s in enumerate(trace.get("steps", []), 1):
        rows.append({
            "trace_question": trace.get("question", "")[:60],
            "step": i,
            "tool": s.get("tool") or "final",
            "latency_ms": s.get("latency_ms", 0),
            "result_len": len(s.get("result") or ""),
            "result_preview": (s.get("result") or "")[:80],
        })
    return rows


def analyze(paths: list[str]) -> pd.DataFrame:
    all_rows = []
    for p in paths:
        all_rows.extend(trace_to_rows(load_trace(p)))
    df = pd.DataFrame(all_rows)
    if df.empty:
        print("Нет шагов в трассах.")
        return df

    lat = np.asarray(df["latency_ms"].values, dtype=np.float64)
    print("=== Общая статистика ===")
    print(f"Всего шагов: {len(df)}")
    print(f"Медиана шага: {np.median(lat):.1f} мс")
    print(f"P95 шага: {np.percentile(lat, 95):.1f} мс")

    print("\n=== По инструментам ===")
    by_tool = df.groupby("tool")["latency_ms"].agg(["count", "mean", "median", "max"])
    print(by_tool.round(1).to_markdown())

    print("\n=== Детали ===")
    print(df[["step", "tool", "latency_ms", "result_len"]].to_markdown(index=False))
    return df


if __name__ == "__main__":
    paths = sys.argv[1:] or ["last_trace.json"]
    analyze(paths)
