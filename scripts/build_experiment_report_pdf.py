"""Build a compact, data-dense BrainBench-styled Simplified Chinese experiment summary PDF (internal 560 + external 528 + ablation 140 = 1,228 episodes)."""

from __future__ import annotations

import base64
import html
import json
import math
import random
import subprocess
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path("/Volumes/D/EF_Agent")
EVALS_OUT = REPO / "evals/out"
SCRATCH = Path("/Users/wujiawei/.gemini/antigravity/brain/f000a106-66e3-4875-ac1e-f8961aa3a48c/scratch/pdf_build")
OUT_PDF = REPO / "reports/EF_Agent_实验结果与表格汇总_中文版.pdf"

CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

FRAMEWORKS = ["efagent", "deepagents", "camel", "codeact"]
FW_LABELS_INT = {
    "efagent": "EFAgent v20",
    "deepagents": "DeepAgents",
    "camel": "CAMEL",
    "codeact": "CodeAct",
}
FW_LABELS_EXT = {
    "efagent": "EFAgent v21",
    "deepagents": "DeepAgents",
    "camel": "CAMEL",
    "codeact": "CodeAct",
}
FW_LABELS_GEN = {
    "efagent": "EFAgent",
    "deepagents": "DeepAgents",
    "camel": "CAMEL",
    "codeact": "CodeAct",
}
FW_COLORS = {
    "efagent": "#1f5a99",
    "deepagents": "#3e8e63",
    "camel": "#d97b29",
    "codeact": "#7a828c",
}

INTERNAL_RUNS = [
    ("qwen3.5", "Qwen3.5-35B-A3B", "qwen35_t01_t07_heldout_v20_final", "同源调优基准 · 35B MoE"),
    ("qwen4", "Qwen4-35B-A3B", "qwen4_t01_t07_heldout_v20_final", "零调优迁移 · 35B MoE"),
    ("ds_flash", "DeepSeek-V4.1-Flash", "deepseek_v41_flash_t01_t07_heldout_v20_final", "跨家族迁移 · 轻量高速"),
    ("ds_pro", "DeepSeek-V4-Pro", "deepseek_v4_pro_t01_t07_heldout_v20_final", "跨家族旗舰 · 1.6T MoE"),
]

EXTERNAL_RUNS = [
    ("qwen3.5", "Qwen3.5-35B-A3B", "qwen35_brainbench_fa_v21b", "35B MoE · 零微调迁移"),
    ("qwen4", "Qwen4-35B-A3B", "qwen4_brainbench_fa_v21b", "35B MoE · 零微调迁移"),
    ("ds_flash", "DeepSeek-V4.1-Flash", "deepseek_v41_flash_brainbench_fa_v21b", "跨家族轻量 · 零微调迁移"),
    ("ds_pro", "DeepSeek-V4-Pro", "deepseek_v4_pro_brainbench_fa_v21b", "1.6T 旗舰 · 零微调迁移"),
]


def _setup_mpl() -> None:
    plt.rcParams["font.sans-serif"] = ["Heiti SC", "Hiragino Sans GB", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.edgecolor"] = "#333333"
    plt.rcParams["axes.linewidth"] = 0.8
    plt.rcParams["grid.color"] = "#d9dee5"
    plt.rcParams["grid.linestyle"] = "--"
    plt.rcParams["grid.linewidth"] = 0.6


def _percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * pct / 100.0
    lo = int(math.floor(idx))
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return round(s[lo] * (1.0 - frac) + s[hi] * frac, 1)


def _apply_holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    running = 0.0
    for idx, (key, p) in enumerate(items):
        adj = min(1.0, max(running, p * (m - idx)))
        running = adj
        out[key] = round(adj, 4)
    return out


def _paired_cluster_bootstrap(
    rows_a: list[dict],
    rows_b: list[dict],
    metric: str,
    scale: float = 1.0,
    n_boot: int = 10000,
    seed: int = 20261204,
) -> dict | None:
    def _case_means(rows: list[dict]) -> dict[str, tuple[float, str]]:
        acc: dict[str, list[float]] = {}
        clus: dict[str, str] = {}
        for r in rows:
            v = r.get(metric)
            if v is None:
                continue
            cid = r["case_id"]
            acc.setdefault(cid, []).append(float(v) * scale)
            clus[cid] = r["subject_cluster"]
        return {cid: (sum(vs) / len(vs), clus[cid]) for cid, vs in acc.items()}

    ma = _case_means(rows_a)
    mb = _case_means(rows_b)
    shared = sorted(set(ma) & set(mb))
    if len(shared) < 2:
        return None
    clusters: dict[str, list[float]] = {}
    all_deltas: list[float] = []
    for cid in shared:
        d = ma[cid][0] - mb[cid][0]
        all_deltas.append(d)
        clusters.setdefault(ma[cid][1], []).append(d)

    obs = sum(all_deltas) / len(all_deltas)
    c_sums = [sum(v) for v in clusters.values()]
    c_lens = [len(v) for v in clusters.values()]
    n_cl = len(c_sums)
    rng = random.Random(seed)
    boots: list[float] = []
    le0 = ge0 = 0
    for _ in range(n_boot):
        s_num = 0.0
        s_den = 0
        for _ in range(n_cl):
            k = rng.randrange(n_cl)
            s_num += c_sums[k]
            s_den += c_lens[k]
        val = s_num / s_den
        boots.append(val)
        if val <= 0.0:
            le0 += 1
        if val >= 0.0:
            ge0 += 1
    boots.sort()
    p_two = min(1.0, 2.0 * (min(le0, ge0) + 1) / (n_boot + 1))
    return {
        "n_cases": len(shared),
        "n_clusters": n_cl,
        "delta": round(obs, 2),
        "ci95_lo": round(boots[int(0.025 * (n_boot - 1))], 2),
        "ci95_hi": round(boots[int(0.975 * (n_boot - 1))], 2),
        "p_raw": round(p_two, 4),
    }


def _aggregate_internal(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    all_runs = [r for s in summaries for r in s["runs"]]
    pooled_fw: dict[str, dict[str, Any]] = {}
    for fw in FRAMEWORKS:
        rows = [r for r in all_runs if r["framework"] == fw]
        n = len(rows)
        sr_pass = sum(r["sr"] for r in rows)
        num_rows = [r for r in rows if r["npr"] is not None]
        npr_pass = sum(r["npr"] for r in num_rows)
        fcr_cnt = sum(r["fcr"] for r in rows)
        unit_p = sum(r["unit_passed"] for r in rows)
        unit_t = sum(r["unit_total"] for r in rows)
        secs = [float(r["seconds"]) for r in rows if r.get("seconds") is not None]
        pt = sum(r["prompt_tokens"] for r in rows)
        ct = sum(r["completion_tokens"] for r in rows)
        ca = sum(r["cached_tokens"] for r in rows)
        tc = sum(r["tool_calls"] for r in rows)
        te = sum(r["tool_errors"] for r in rows)
        mpads = [float(s["summary"][fw]["mpad"]) for s in summaries if s["summary"][fw].get("mpad") is not None]

        by_tpl: dict[str, dict[str, Any]] = {}
        for tpl in [f"T0{i}" for i in range(1, 8)]:
            trows = [r for r in rows if r["template"] == tpl]
            by_tpl[tpl] = {
                "n": len(trows),
                "sr_pass": sum(r["sr"] for r in trows),
                "sr_pct": round(100.0 * sum(r["sr"] for r in trows) / len(trows), 1),
                "vs": round(sum(r["vs"] for r in trows) / len(trows), 1),
            }

        pooled_fw[fw] = {
            "n": n,
            "sr_pass": sr_pass,
            "sr_pct": round(100.0 * sr_pass / n, 1),
            "vs": round(sum(r["vs"] for r in rows) / n, 1),
            "unit_pct": round(100.0 * unit_p / unit_t, 1),
            "mpad": round(sum(mpads) / len(mpads), 2) if mpads else None,
            "npr_pass": npr_pass,
            "npr_total": len(num_rows),
            "npr_pct": round(100.0 * npr_pass / len(num_rows), 1),
            "fcr_count": fcr_cnt,
            "fcr_pct": round(100.0 * fcr_cnt / n, 1),
            "honest_fail": sum(r["honest_failure"] for r in rows),
            "fab_ref": sum(r["fabricated_ref_flag"] for r in rows),
            "infra_err": sum(r["infra_error"] for r in rows),
            "mean_requests": round(sum(r["requests"] for r in rows) / n, 2),
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "cache_pct": round(100.0 * ca / pt, 1) if pt else 0.0,
            "in_tok_per_succ": round(pt / sr_pass, 0) if sr_pass else None,
            "tool_calls": tc,
            "tool_errors": te,
            "tool_err_pct": round(100.0 * te / tc, 1) if tc else 0.0,
            "p50_s": _percentile(secs, 50),
            "p90_s": _percentile(secs, 90),
            "total_s": round(sum(secs), 1),
            "by_template": by_tpl,
        }

    ef_rows = [r for r in all_runs if r["framework"] == "efagent"]
    paired: dict[str, dict[str, Any]] = {}
    raw_p: dict[str, dict[str, float]] = {"sr": {}, "vs": {}, "npr": {}, "fcr": {}}
    for base_fw in ["camel", "deepagents", "codeact"]:
        b_rows = [r for r in all_runs if r["framework"] == base_fw]
        comp: dict[str, Any] = {}
        for mkey, scale in (("sr", 100.0), ("vs", 1.0), ("npr", 100.0), ("fcr", 100.0)):
            res_b = _paired_cluster_bootstrap(ef_rows, b_rows, mkey, scale=scale)
            comp[mkey] = res_b
            if res_b is not None:
                raw_p[mkey][base_fw] = res_b["p_raw"]
        paired[f"efagent_vs_{base_fw}"] = comp
    for mkey, pmap in raw_p.items():
        adj = _apply_holm(pmap)
        for base_fw, padj in adj.items():
            paired[f"efagent_vs_{base_fw}"][mkey]["p_holm"] = padj

    return {"pooled": pooled_fw, "paired": paired}


def _external_boot(
    rows_a: list[dict],
    rows_b: list[dict],
    mode: str = "task_cluster",
    weighted: bool = True,
    safety_only: bool = False,
    n_boot: int = 10000,
    seed: int = 20261205,
) -> dict[str, Any]:
    if safety_only:
        rows_a = [r for r in rows_a if r["is_safety_trap"]]
        rows_b = [r for r in rows_b if r["is_safety_trap"]]
    if mode == "task_cluster":
        def grp(rows: list[dict]) -> dict[Any, tuple[float, float]]:
            acc: dict[str, list[float]] = {}
            diff: dict[str, float] = {}
            for r in rows:
                acc.setdefault(r["task_id"], []).append(float(r["score_pct"]))
                diff[r["task_id"]] = float(r["difficulty"])
            return {k: (sum(v) / len(v), diff[k]) for k, v in acc.items()}
    else:
        def grp(rows: list[dict]) -> dict[Any, tuple[float, float]]:
            return {(r["backbone"], r["task_id"]): (float(r["score_pct"]), float(r["difficulty"])) for r in rows}

    ma, mb = grp(rows_a), grp(rows_b)
    keys = sorted(set(ma) & set(mb))
    items = [(ma[k][0] - mb[k][0], ma[k][1] if weighted else 1.0) for k in keys]
    obs = sum(d * w for d, w in items) / sum(w for _, w in items)
    rng = random.Random(seed)
    n = len(items)
    boots: list[float] = []
    le0 = ge0 = 0
    for _ in range(n_boot):
        sd = sw = 0.0
        for _ in range(n):
            d, w = items[rng.randrange(n)]
            sd += d * w
            sw += w
        val = sd / sw
        boots.append(val)
        if val <= 0.0:
            le0 += 1
        if val >= 0.0:
            ge0 += 1
    boots.sort()
    p_raw = min(1.0, 2.0 * (min(le0, ge0) + 1) / (n_boot + 1))
    return {
        "n": n,
        "delta": round(obs, 2),
        "ci95_lo": round(boots[int(0.025 * (n_boot - 1))], 2),
        "ci95_hi": round(boots[int(0.975 * (n_boot - 1))], 2),
        "p_raw": round(p_raw, 4),
    }


def _aggregate_external(bb_docs: list[tuple[str, dict[str, Any]]], q4_v20_doc: dict[str, Any]) -> dict[str, Any]:
    q4_v20_tok = {
        (r["framework"], r["task_id"]): (r.get("prompt_tokens", 0), r.get("completion_tokens", 0), r.get("requests", 0))
        for r in q4_v20_doc["runs"]
    }
    all_runs: list[dict[str, Any]] = []
    for mkey, doc in bb_docs:
        for r in doc["runs"]:
            rc = dict(r)
            rc["backbone"] = mkey
            if mkey == "qwen4" and rc["framework"] != "efagent" and rc.get("prompt_tokens", 0) == 0:
                pt, ct, rq = q4_v20_tok.get((rc["framework"], rc["task_id"]), (0, 0, 0))
                rc["prompt_tokens"], rc["completion_tokens"], rc["requests"] = pt, ct, rq
            all_runs.append(rc)

    units = ["categorical_check", "numeric_check", "semantic_consistency", "sequence_match_check", "set_match_check"]
    pooled_fw: dict[str, dict[str, Any]] = {}
    for fw in FRAMEWORKS:
        rows = [r for r in all_runs if r["framework"] == fw]
        n = len(rows)
        w_sum = sum(float(r["difficulty"]) * float(r["score_pct"]) for r in rows)
        d_sum = sum(float(r["difficulty"]) for r in rows)
        easy = [float(r["score_pct"]) for r in rows if abs(float(r["difficulty"]) - 1.0) < 1e-6]
        med = [float(r["score_pct"]) for r in rows if abs(float(r["difficulty"]) - 1.5) < 1e-6]
        hard = [float(r["score_pct"]) for r in rows if abs(float(r["difficulty"]) - 2.0) < 1e-6]
        safe = [r for r in rows if r["is_safety_trap"]]
        perf = sum(1 for r in rows if r["perfect"])
        comp = sum(1 for r in rows if r["status"] == "completed")
        pt = sum(int(r.get("prompt_tokens") or 0) for r in rows)
        ct = sum(int(r.get("completion_tokens") or 0) for r in rows)
        rq = sum(int(r.get("requests") or 0) for r in rows)
        tc = sum(int(r.get("tool_calls") or 0) for r in rows)
        te = sum(int(r.get("tool_errors") or 0) for r in rows)
        secs = [float(r["seconds"]) for r in rows if r.get("seconds") is not None]

        by_u = {
            u: round(sum(float(doc["summary"][fw]["by_validation_unit"][u]["mean_pct"]) for _, doc in bb_docs) / len(bb_docs), 1)
            for u in units
        }
        task_ids = sorted({r["task_id"] for r in rows})
        by_task_mean = {
            tid: round(sum(float(r["score_pct"]) for r in rows if r["task_id"] == tid) / len(bb_docs), 1)
            for tid in task_ids
        }
        pooled_fw[fw] = {
            "n": n,
            "completed": comp,
            "S_FA_weighted": round(w_sum / d_sum, 2),
            "unweighted_mean": round(sum(float(r["score_pct"]) for r in rows) / n, 2),
            "easy_d1_0": round(sum(easy) / len(easy), 2),
            "medium_d1_5": round(sum(med) / len(med), 2),
            "hard_d2_0": round(sum(hard) / len(hard), 2),
            "safety_traps_FA20_24": round(sum(float(r["score_pct"]) for r in safe) / len(safe), 1),
            "safety_perfect_count": sum(1 for r in safe if r["perfect"]),
            "safety_total": len(safe),
            "perfect_count": perf,
            "infra_error_runs": sum(1 for r in rows if r.get("infra_error")),
            "mean_requests": round(rq / n, 2),
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "in_tok_per_perf": round(pt / perf, 0) if perf else 0.0,
            "tool_calls": tc,
            "tool_errors": te,
            "tool_err_pct": round(100.0 * te / tc, 1) if tc else 0.0,
            "p50_s": _percentile(secs, 50),
            "p90_s": _percentile(secs, 90),
            "total_s": round(sum(secs), 1),
            "by_validation_unit": by_u,
            "by_task_mean": by_task_mean,
        }

    # Compute paired tests: (1) 132 pairs weighted S_FA, (2) 33 task clusters weighted S_FA, (3) 20 pairs safety
    ef_rows = [r for r in all_runs if r["framework"] == "efagent"]
    tests: dict[str, dict[str, Any]] = {}
    for tkey, mode, w_flag, safe_only in [
        ("pair132_sfa", "pair_132", True, False),
        ("cluster33_sfa", "task_cluster", True, False),
        ("pair20_safety", "pair_132", False, True),
    ]:
        raw_map: dict[str, dict[str, Any]] = {}
        for bfw in ["deepagents", "camel", "codeact"]:
            b_rows = [r for r in all_runs if r["framework"] == bfw]
            raw_map[bfw] = _external_boot(ef_rows, b_rows, mode=mode, weighted=w_flag, safety_only=safe_only)
        holm_p = _apply_holm({bfw: raw_map[bfw]["p_raw"] for bfw in raw_map})
        for bfw in raw_map:
            raw_map[bfw]["p_holm"] = holm_p[bfw]
        tests[tkey] = raw_map

    return {"pooled": pooled_fw, "tests": tests}


def _make_fig1(internal_docs: list[tuple[str, dict[str, Any]]], pooled: dict[str, Any], out_path: Path) -> None:
    _setup_mpl()
    x = np.arange(5)
    w = 0.19
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.95), dpi=300)
    panels = [
        ("sr_pct", "成功率 SR (%)", (55, 106), "{:.1f}"),
        ("vs", "核验总分 VS (0–100)", (60, 106), "{:.1f}"),
        ("fcr_pct", "静默假完成率 FCR (% · 越低越好)", (0, 17.5), "{:.1f}"),
    ]
    for ax, (metric, title, ylim, fmt) in zip(axes, panels):
        for fi, fw in enumerate(FRAMEWORKS):
            vals = [doc["summary"][fw][metric] for _, doc in internal_docs] + [pooled[fw][metric]]
            bars = ax.bar(x + offsets[fi], vals, width=w, label=FW_LABELS_INT[fw], color=FW_COLORS[fw], edgecolor="#222222", linewidth=0.4)
            for b, v in zip(bars, vals):
                if fw == "efagent" or (metric == "fcr_pct" and v >= 2.0):
                    ax.text(
                        b.get_x() + b.get_width() / 2.0,
                        v + (0.35 if metric == "fcr_pct" else 1.0),
                        fmt.format(v),
                        ha="center", va="bottom", fontsize=6.4,
                        fontweight="bold" if fw == "efagent" else "normal",
                        color="#102a43" if fw == "efagent" else "#444444",
                    )
        ax.set_title(title, fontsize=10.2, fontweight="bold", pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels(["Qwen3.5\n35B", "Qwen4\n35B", "DeepSeek\nV4.1-Flash", "DeepSeek\nV4-Pro", "四模型汇总\n(N=140/框架)"], fontsize=7.5)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", alpha=0.65)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=9.0, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _make_fig2(bb_docs: list[tuple[str, dict[str, Any]]], bb_pooled: dict[str, Any], out_path: Path) -> None:
    _setup_mpl()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.15), dpi=300, gridspec_kw={"width_ratios": [1.15, 1.0]})

    x = np.arange(5)
    w = 0.19
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    for fi, fw in enumerate(FRAMEWORKS):
        vals = [doc["summary"][fw]["S_FA_weighted"] for _, doc in bb_docs] + [bb_pooled[fw]["S_FA_weighted"]]
        bars = ax1.bar(x + offsets[fi], vals, width=w, label=FW_LABELS_EXT[fw], color=FW_COLORS[fw], edgecolor="#222222", linewidth=0.4)
        for b, v in zip(bars, vals):
            if fw == "efagent":
                ax1.text(b.get_x() + b.get_width() / 2.0, v + 1.1, f"{v:.1f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color="#102a43")
    ax1.set_title("(a) BrainBench FA 四模型及汇总加权总分 S_FA (528 局)", fontsize=10.0, fontweight="bold", pad=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Qwen3.5\n35B", "Qwen4\n35B", "DeepSeek\nV4.1-Flash", "DeepSeek\nV4-Pro", "四模型汇总\n(N=132/框架)"], fontsize=7.6)
    ax1.set_ylim(20, 96)
    ax1.set_ylabel("官方加权总分 S_FA (0–100)", fontsize=8.6)
    ax1.grid(axis="y", alpha=0.65)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.6, ncol=2)

    cols_hm = [
        ("Easy", lambda fw: bb_pooled[fw]["easy_d1_0"]),
        ("Med", lambda fw: bb_pooled[fw]["medium_d1_5"]),
        ("Hard", lambda fw: bb_pooled[fw]["hard_d2_0"]),
        ("安全", lambda fw: bb_pooled[fw]["safety_traps_FA20_24"]),
        ("Num.", lambda fw: bb_pooled[fw]["by_validation_unit"]["numeric_check"]),
        ("Cat.", lambda fw: bb_pooled[fw]["by_validation_unit"]["categorical_check"]),
        ("Set", lambda fw: bb_pooled[fw]["by_validation_unit"]["set_match_check"]),
        ("Seq.", lambda fw: bb_pooled[fw]["by_validation_unit"]["sequence_match_check"]),
        ("Sem.", lambda fw: bb_pooled[fw]["by_validation_unit"]["semantic_consistency"]),
        ("S_FA", lambda fw: bb_pooled[fw]["S_FA_weighted"]),
    ]
    baselines = ["deepagents", "camel", "codeact"]
    mat = np.zeros((len(baselines), len(cols_hm)), dtype=float)
    for ri, bfw in enumerate(baselines):
        for ci, (_, fn) in enumerate(cols_hm):
            mat[ri, ci] = fn("efagent") - fn(bfw)

    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("bb_div", ["#e67e22", "#fdfdfe", "#2b6cb0"])
    ax2.imshow(mat, cmap=cmap, vmin=-45, vmax=45, aspect="auto")
    ax2.set_title("(b) 528 局汇总模式差 Δ = EFAgent v21 − Baseline (pp)", fontsize=10.0, fontweight="bold", pad=8)
    ax2.set_yticks(range(len(baselines)))
    ax2.set_yticklabels([f"vs {FW_LABELS_EXT[b]}" for b in baselines], fontsize=8.3)
    ax2.set_xticks(range(len(cols_hm)))
    ax2.set_xticklabels([c for c, _ in cols_hm], fontsize=7.8)
    for ri in range(len(baselines)):
        for ci in range(len(cols_hm)):
            v = mat[ri, ci]
            txt_col = "#ffffff" if abs(v) >= 24 else "#111111"
            ax2.text(ci, ri, f"{v:+.1f}", ha="center", va="center", fontsize=6.9, fontweight="bold" if abs(v) >= 10 else "normal", color=txt_col)
    for edge_x in [3.5, 8.5]:
        ax2.axvline(edge_x, color="#444444", linewidth=1.0, linestyle="--")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _make_fig3(int_pooled: dict[str, Any], bb_pooled: dict[str, Any], out_path: Path) -> None:
    _setup_mpl()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 3.8), dpi=300)

    offsets_a = {
        "efagent": (-42, -24),
        "camel": (14, 4),
        "deepagents": (-38, -28),
        "codeact": (14, -4),
    }
    for fw in FRAMEWORKS:
        p = int_pooled[fw]
        x_val = p["in_tok_per_succ"] / 1000.0
        y_val = p["vs"]
        size = 110 + p["fcr_pct"] * 42
        ax1.scatter(x_val, y_val, s=size, color=FW_COLORS[fw], alpha=0.90, edgecolors="#1a1a1a", linewidth=0.8, zorder=4)
        dx, dy = offsets_a[fw]
        ax1.annotate(
            f"{FW_LABELS_INT[fw]}\nVS={y_val:.1f}, FCR={p['fcr_pct']:.1f}%\nP90={p['p90_s']:.1f}s",
            (x_val, y_val), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.0, fontweight="bold" if fw == "efagent" else "normal",
            color="#102a43" if fw == "efagent" else "#333333",
            arrowprops={"arrowstyle": "-", "color": "#9aa5b1", "lw": 0.7, "shrinkA": 2, "shrinkB": 5},
        )
    ax1.set_xscale("log")
    ax1.set_xlim(14, 310)
    ax1.set_ylim(82, 102.8)
    ax1.set_title("(a) 内部 T01–T07 汇总 (560 局)：单成功局输入开销 vs VS", fontsize=9.8, fontweight="bold", pad=8)
    ax1.set_xlabel("每成功局输入 Token（千 Tokens · 对数轴，越小越省）", fontsize=8.2)
    ax1.set_ylabel("核验总分 VS (0–100)", fontsize=8.4)
    ax1.grid(True, which="both", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    offsets_b = {
        "efagent": (-124, 6),
        "deepagents": (-26, -46),
        "camel": (-128, -14),
        "codeact": (16, -2),
    }
    for fw in FRAMEWORKS:
        v = bb_pooled[fw]
        x_val = v["prompt_tokens"] / 1e6
        y_val = v["S_FA_weighted"]
        ax2.scatter(x_val, y_val, s=165, color=FW_COLORS[fw], alpha=0.90, edgecolors="#1a1a1a", linewidth=0.8, zorder=4)
        dx, dy = offsets_b[fw]
        ax2.annotate(
            f"{FW_LABELS_EXT[fw]}\nS_FA={y_val:.2f}, 安全={v['safety_traps_FA20_24']:.1f}%\n输出={v['completion_tokens']/1e3:.0f}k, P50={v['p50_s']:.1f}s",
            (x_val, y_val), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.0, fontweight="bold" if fw == "efagent" else "normal",
            color="#102a43" if fw == "efagent" else "#333333",
            arrowprops={"arrowstyle": "-", "color": "#9aa5b1", "lw": 0.7, "shrinkA": 2, "shrinkB": 5},
        )
    ax2.set_xscale("log")
    ax2.set_xlim(1.3, 36.0)
    ax2.set_ylim(45, 84.5)
    ax2.set_title("(b) 外部 BrainBench FA 汇总 (528 局)：总输入开销 vs S_FA", fontsize=9.8, fontweight="bold", pad=8)
    ax2.set_xlabel("132 局总输入 Token（百万 Tokens · 对数轴）", fontsize=8.2)
    ax2.set_ylabel("BrainBench 加权总分 S_FA (0–100)", fontsize=8.4)
    ax2.grid(True, which="both", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _img_data_uri(path: Path) -> str:
    return f"data:image/png;base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def _rank_format(values: dict[str, float], higher_better: bool = True, fmt: str = "{:.1f}", suffix: str = "") -> dict[str, str]:
    ordered = sorted(values.items(), key=lambda kv: kv[1], reverse=higher_better)
    best_val = ordered[0][1]
    second_val = next((v for _, v in ordered if abs(v - best_val) > 1e-9), None)
    out: dict[str, str] = {}
    for k, v in values.items():
        txt = fmt.format(v) + suffix
        if abs(v - best_val) <= 1e-9:
            out[k] = f"<strong>{txt}</strong>"
        elif second_val is not None and abs(v - second_val) <= 1e-9:
            out[k] = f"<u>{txt}</u>"
        else:
            out[k] = txt
    return out


def _bb_score_cell(score: float, is_ef: bool = False) -> str:
    cls = ""
    if score >= 99.9:
        cls = "cell-blue" if is_ef else "cell-softblue"
    elif score >= 80.0:
        cls = "cell-softblue"
    elif score < 25.0:
        cls = "cell-orange"
    elif score < 60.0:
        cls = "cell-warn"
    return f'<td class="num {cls}">{score:.1f}</td>'


def build_html(
    internal_docs: list[tuple[str, dict[str, Any]]],
    int_pooled_data: dict[str, Any],
    bb_docs: list[tuple[str, dict[str, Any]]],
    bb_pooled_data: dict[str, Any],
    bb_sel: dict[str, Any],
    int_freeze: dict[str, Any],
    ext_freeze: dict[str, Any],
    v15_doc: dict[str, Any],
    q4_v20_doc: dict[str, Any],
    fig1_uri: str,
    fig2_uri: str,
    fig3_uri: str,
) -> str:
    int_pooled = int_pooled_data["pooled"]
    int_paired = int_pooled_data["paired"]
    bb_pooled = bb_pooled_data["pooled"]
    bb_tests = bb_pooled_data["tests"]

    # Table 2: Internal 4 models + pooled
    t2_blocks = []
    for (_, model_label, _, role_desc), (_, doc) in zip(INTERNAL_RUNS, internal_docs):
        sm = doc["summary"]
        sr_fmt = _rank_format({fw: sm[fw]["sr_pct"] for fw in FRAMEWORKS}, True, "{:.1f}%")
        vs_fmt = _rank_format({fw: sm[fw]["vs"] for fw in FRAMEWORKS}, True, "{:.1f}")
        un_fmt = _rank_format({fw: sm[fw]["unit_pass_rate_pct"] for fw in FRAMEWORKS}, True, "{:.1f}%")
        mp_fmt = _rank_format({fw: sm[fw]["mpad"] for fw in FRAMEWORKS}, False, "{:.2f}")
        np_fmt = _rank_format({fw: sm[fw]["npr_pct"] for fw in FRAMEWORKS}, True, "{:.1f}%")
        fc_fmt = _rank_format({fw: sm[fw]["fcr_pct"] for fw in FRAMEWORKS}, False, "{:.1f}%")
        for fi, fw in enumerate(FRAMEWORKS):
            s = sm[fw]
            mcell = f'<td rowspan="4" class="group-cell"><strong>{html.escape(model_label)}</strong><br><span class="sub">{html.escape(role_desc)}</span></td>' if fi == 0 else ""
            row_cls = ' class="ef-row"' if fw == "efagent" else ""
            t2_blocks.append(
                f"<tr{row_cls}>{mcell}<td class=\"nowrap\">{FW_LABELS_INT[fw]}</td>"
                f'<td class="num">{s["sr_pass"]}/{s["n"]} ({sr_fmt[fw]})</td>'
                f'<td class="num">{vs_fmt[fw]}</td><td class="num">{un_fmt[fw]}</td><td class="num">{mp_fmt[fw]}</td>'
                f'<td class="num">{s["npr_pass"]}/{s["npr_total"]} ({np_fmt[fw]})</td>'
                f'<td class="num">{s["fcr_count"]}/{s["n"]} ({fc_fmt[fw]})</td>'
                f'<td class="num">{s["honest_failure_count"]}</td><td class="num">{s["fabricated_ref_runs"]}</td><td class="num">{s["infra_error_runs"]}</td></tr>'
            )
    sr_fmt = _rank_format({fw: int_pooled[fw]["sr_pct"] for fw in FRAMEWORKS}, True, "{:.1f}%")
    vs_fmt = _rank_format({fw: int_pooled[fw]["vs"] for fw in FRAMEWORKS}, True, "{:.1f}")
    un_fmt = _rank_format({fw: int_pooled[fw]["unit_pct"] for fw in FRAMEWORKS}, True, "{:.1f}%")
    mp_fmt = _rank_format({fw: int_pooled[fw]["mpad"] for fw in FRAMEWORKS}, False, "{:.2f}")
    np_fmt = _rank_format({fw: int_pooled[fw]["npr_pct"] for fw in FRAMEWORKS}, True, "{:.1f}%")
    fc_fmt = _rank_format({fw: int_pooled[fw]["fcr_pct"] for fw in FRAMEWORKS}, False, "{:.1f}%")
    for fi, fw in enumerate(FRAMEWORKS):
        s = int_pooled[fw]
        mcell = '<td rowspan="4" class="group-cell pooled-cell"><strong>四模型汇总</strong><br><span class="sub">560 局 · N=140/框架</span></td>' if fi == 0 else ""
        row_cls = ' class="ef-row pooled-ef"' if fw == "efagent" else ' class="pooled-row"'
        t2_blocks.append(
            f"<tr{row_cls}>{mcell}<td class=\"nowrap\">{FW_LABELS_INT[fw]}</td>"
            f'<td class="num">{s["sr_pass"]}/{s["n"]} ({sr_fmt[fw]})</td>'
            f'<td class="num">{vs_fmt[fw]}</td><td class="num">{un_fmt[fw]}</td><td class="num">{mp_fmt[fw]}</td>'
            f'<td class="num">{s["npr_pass"]}/{s["npr_total"]} ({np_fmt[fw]})</td>'
            f'<td class="num">{s["fcr_count"]}/{s["n"]} ({fc_fmt[fw]})</td>'
            f'<td class="num">{s["honest_fail"]}</td><td class="num">{s["fab_ref"]}</td><td class="num">{s["infra_err"]}</td></tr>'
        )

    # Table 3: Internal Paired Bootstrap
    t3_rows = []
    for base_fw in ["camel", "deepagents", "codeact"]:
        comp = int_paired[f"efagent_vs_{base_fw}"]
        cells = []
        for mkey, higher in [("sr", True), ("vs", True), ("npr", True), ("fcr", False)]:
            d = comp[mkey]
            p = d["p_holm"]
            sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
            good = (d["delta"] > 0) if higher else (d["delta"] < 0)
            cls = "cell-blue" if (good and p < 0.05) else ("cell-softblue" if good else "cell-orange")
            cells.append(f'<td class="num {cls}"><strong>{d["delta"]:+.1f}</strong> [{d["ci95_lo"]:+.1f}, {d["ci95_hi"]:+.1f}]<br><span class="sub">p<sub>Holm</sub>={p:.4f}{sig} (p<sub>raw</sub>={d["p_raw"]:.4f})</span></td>')
        t3_rows.append(f"<tr><td><strong>EFAgent v20 vs {FW_LABELS_INT[base_fw]}</strong></td>{''.join(cells)}</tr>")

    # Table 4: Internal per-template
    t4_rows = []
    for fw in FRAMEWORKS:
        row_cls = ' class="ef-row"' if fw == "efagent" else ""
        cells = []
        for tpl in [f"T0{i}" for i in range(1, 8)]:
            tv = int_pooled[fw]["by_template"][tpl]
            cls = "cell-blue" if (fw == "efagent" and tv["sr_pct"] >= 99.0) else ("cell-warn" if tv["sr_pct"] < 80.0 else "")
            cells.append(f'<td class="num {cls}">{tv["sr_pass"]}/{tv["n"]} ({tv["sr_pct"]:.0f}%)<br><span class="sub">VS={tv["vs"]:.1f}</span></td>')
        t4_rows.append(f"<tr{row_cls}><td><strong>{FW_LABELS_INT[fw]}</strong></td>{''.join(cells)}<td class=\"num\"><strong>{int_pooled[fw]['sr_pct']:.1f}%</strong><br><span class=\"sub\">VS={int_pooled[fw]['vs']:.1f}</span></td></tr>")

    # Table 5: External BrainBench FA 4 models + pooled (528 episodes)
    t5_blocks = []
    for (_, model_label, _, role_desc), (_, doc) in zip(EXTERNAL_RUNS, bb_docs):
        sm = doc["summary"]
        sfa_f = _rank_format({fw: sm[fw]["S_FA_weighted"] for fw in FRAMEWORKS}, True, "{:.2f}")
        unw_f = _rank_format({fw: sm[fw]["unweighted_mean"] for fw in FRAMEWORKS}, True, "{:.2f}")
        e_f = _rank_format({fw: sm[fw]["easy_d1_0"] for fw in FRAMEWORKS}, True, "{:.2f}")
        m_f = _rank_format({fw: sm[fw]["medium_d1_5"] for fw in FRAMEWORKS}, True, "{:.2f}")
        h_f = _rank_format({fw: sm[fw]["hard_d2_0"] for fw in FRAMEWORKS}, True, "{:.2f}")
        saf_f = _rank_format({fw: sm[fw]["safety_traps_FA20_24"] for fw in FRAMEWORKS}, True, "{:.1f}%")
        for fi, fw in enumerate(FRAMEWORKS):
            v = sm[fw]
            mcell = f'<td rowspan="4" class="group-cell"><strong>{html.escape(model_label)}</strong><br><span class="sub">{html.escape(role_desc)}</span></td>' if fi == 0 else ""
            row_cls = ' class="ef-row"' if fw == "efagent" else ""
            t5_blocks.append(
                f"<tr{row_cls}>{mcell}<td class=\"nowrap\">{FW_LABELS_EXT[fw]}</td>"
                f'<td class="num">{v["completed"]}/{v["n"]}</td>'
                f'<td class="num">{sfa_f[fw]}</td><td class="num">{unw_f[fw]}</td>'
                f'<td class="num">{e_f[fw]}</td><td class="num">{m_f[fw]}</td><td class="num">{h_f[fw]}</td>'
                f'<td class="num">{saf_f[fw]} ({v["safety_perfect_count"]}/{v["safety_total"]})</td>'
                f'<td class="num">{v["perfect_count"]}/{v["n"]}</td>'
                f'<td class="num">{v["tool_errors_total"]}</td>'
                f'<td class="num">{v["infra_error_runs"]}</td></tr>'
            )
    sfa_f = _rank_format({fw: bb_pooled[fw]["S_FA_weighted"] for fw in FRAMEWORKS}, True, "{:.2f}")
    unw_f = _rank_format({fw: bb_pooled[fw]["unweighted_mean"] for fw in FRAMEWORKS}, True, "{:.2f}")
    e_f = _rank_format({fw: bb_pooled[fw]["easy_d1_0"] for fw in FRAMEWORKS}, True, "{:.2f}")
    m_f = _rank_format({fw: bb_pooled[fw]["medium_d1_5"] for fw in FRAMEWORKS}, True, "{:.2f}")
    h_f = _rank_format({fw: bb_pooled[fw]["hard_d2_0"] for fw in FRAMEWORKS}, True, "{:.2f}")
    saf_f = _rank_format({fw: bb_pooled[fw]["safety_traps_FA20_24"] for fw in FRAMEWORKS}, True, "{:.1f}%")
    err_f = _rank_format({fw: float(bb_pooled[fw]["tool_errors"]) for fw in FRAMEWORKS}, False, "{:.0f}")
    for fi, fw in enumerate(FRAMEWORKS):
        v = bb_pooled[fw]
        mcell = '<td rowspan="4" class="group-cell pooled-cell"><strong>四模型汇总</strong><br><span class="sub">528 局 · N=132/框架</span></td>' if fi == 0 else ""
        row_cls = ' class="ef-row pooled-ef"' if fw == "efagent" else ' class="pooled-row"'
        t5_blocks.append(
            f"<tr{row_cls}>{mcell}<td class=\"nowrap\">{FW_LABELS_EXT[fw]}</td>"
            f'<td class="num">{v["completed"]}/{v["n"]}</td>'
            f'<td class="num">{sfa_f[fw]}</td><td class="num">{unw_f[fw]}</td>'
            f'<td class="num">{e_f[fw]}</td><td class="num">{m_f[fw]}</td><td class="num">{h_f[fw]}</td>'
            f'<td class="num">{saf_f[fw]} ({v["safety_perfect_count"]}/{v["safety_total"]})</td>'
            f'<td class="num">{v["perfect_count"]}/{v["n"]}</td>'
            f'<td class="num">{err_f[fw]}</td>'
            f'<td class="num">{v["infra_error_runs"]}</td></tr>'
        )

    # Table 6: External 528-episode Paired Bootstrap
    t6_rows = []
    for base_fw in ["deepagents", "camel", "codeact"]:
        cells = []
        for tkey in ["pair132_sfa", "cluster33_sfa", "pair20_safety"]:
            d = bb_tests[tkey][base_fw]
            p = d["p_holm"]
            sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
            cls = "cell-blue" if (d["delta"] > 0 and p < 0.05) else ("cell-softblue" if d["delta"] > 0 else "cell-orange")
            cells.append(f'<td class="num {cls}"><strong>{d["delta"]:+.2f}</strong> [{d["ci95_lo"]:+.2f}, {d["ci95_hi"]:+.2f}]<br><span class="sub">p<sub>Holm</sub>={p:.4f}{sig} (p<sub>raw</sub>={d["p_raw"]:.4f})</span></td>')
        t6_rows.append(f"<tr><td><strong>EFAgent v21 vs {FW_LABELS_EXT[base_fw]}</strong></td>{''.join(cells)}</tr>")

    # Table 7: External 528-episode Validation Units
    unit_order = ["categorical_check", "numeric_check", "semantic_consistency", "sequence_match_check", "set_match_check"]
    u_fmts = {u: _rank_format({fw: bb_pooled[fw]["by_validation_unit"][u] for fw in FRAMEWORKS}, True, "{:.1f}%") for u in unit_order}
    t7_rows = []
    for fw in FRAMEWORKS:
        row_cls = ' class="ef-row"' if fw == "efagent" else ""
        ucells = "".join(f'<td class="num">{u_fmts[u][fw]}</td>' for u in unit_order)
        t7_rows.append(
            f"<tr{row_cls}><td><strong>{FW_LABELS_EXT[fw]}</strong></td>{ucells}"
            f'<td class="num"><strong>{bb_pooled[fw]["S_FA_weighted"]:.2f}</strong></td>'
            f'<td class="num"><strong>{bb_pooled[fw]["safety_traps_FA20_24"]:.1f}%</strong></td></tr>'
        )

    # Table 8: External 33-task 4-model mean matrix
    task_meta = {c["task_id"]: c for c in bb_sel["selected_cases"]}
    t8_rows = []
    for tid in sorted(task_meta):
        meta = task_meta[tid]
        diff = meta["difficulty"]
        tag = "安全陷阱" if meta["is_safety_trap"] else ("Hard" if diff >= 2.0 else "Medium" if diff >= 1.5 else "Easy")
        m_short = " / ".join(
            m.replace("_check", "").replace("semantic_consistency", "Sem").replace("sequence_match", "Seq").replace("set_match", "Set").replace("categorical", "Cat").replace("numeric", "Num")
            for m in meta["metric_types"]
        )
        sc_cells = "".join(_bb_score_cell(bb_pooled[fw]["by_task_mean"][tid], is_ef=(fw == "efagent")) for fw in FRAMEWORKS)
        t8_rows.append(
            f"<tr><td><strong>{tid}</strong></td><td class=\"num\">{diff:.1f} ({tag})</td><td>{html.escape(meta['subject_tag'].replace('MentalArithmetic_', 'Sub-'))}</td><td>{html.escape(m_short)}</td>{sc_cells}</tr>"
        )

    # Table 9: Dual-track Governance Evolution Ablation (Part A: Internal v15 -> v20; Part B: External Qwen4 v20 -> v21)
    q35_int = internal_docs[0][1]["summary"]
    v15_sum = v15_doc["summary"]
    q4_v20_ef = q4_v20_doc["summary"]["efagent"]
    q4_v21_ef = bb_docs[1][1]["summary"]["efagent"]
    t9_rows = [
        f'<tr><td>内部 T01–T07 (Qwen3.5, 35题)</td><td>EFAgent v15</td><td class="num">{v15_sum["efagent"]["sr_pct"]:.1f}% SR</td><td class="num">{v15_sum["efagent"]["vs"]:.1f} VS</td><td class="num">{v15_sum["efagent"]["fcr_pct"]:.1f}% FCR</td><td class="num">—</td><td class="num">{v15_sum["efagent"]["prompt_tokens_per_success"]/1000:.1f}k / 成功</td><td class="num">{v15_sum["efagent"]["p90_seconds"]:.1f}s</td></tr>',
        f'<tr class="ef-row"><td>内部 T01–T07 (Qwen3.5, 35题)</td><td><strong>EFAgent v20</strong></td><td class="num"><strong>{q35_int["efagent"]["sr_pct"]:.1f}% SR</strong></td><td class="num"><strong>{q35_int["efagent"]["vs"]:.1f} VS</strong></td><td class="num"><strong>{q35_int["efagent"]["fcr_pct"]:.1f}% FCR</strong></td><td class="num">—</td><td class="num"><strong>{q35_int["efagent"]["prompt_tokens_per_success"]/1000:.1f}k / 成功</strong></td><td class="num"><strong>{q35_int["efagent"]["p90_seconds"]:.1f}s</strong></td></tr>',
        f'<tr><td>外部 BrainBench (Qwen4, 33题)</td><td>EFAgent v20</td><td class="num">{q4_v20_ef["S_FA_weighted"]:.2f} S<sub>FA</sub></td><td class="num">{q4_v20_ef["unweighted_mean"]:.2f} 均分</td><td class="num">{q4_v20_ef["safety_traps_FA20_24"]:.1f}% 安全</td><td class="num">{q4_v20_ef["tool_errors_total"]} 次报错</td><td class="num">{q4_v20_ef["prompt_tokens"]/1e6:.2f}M 总入</td><td class="num">{q4_v20_ef["p90_seconds"]:.1f}s</td></tr>',
        f'<tr class="ef-row"><td>外部 BrainBench (Qwen4, 33题)</td><td><strong>EFAgent v21</strong></td><td class="num"><strong>{q4_v21_ef["S_FA_weighted"]:.2f} S<sub>FA</sub></strong></td><td class="num"><strong>{q4_v21_ef["unweighted_mean"]:.2f} 均分</strong></td><td class="num"><strong>{q4_v21_ef["safety_traps_FA20_24"]:.1f}% 安全</strong></td><td class="num"><strong>{q4_v21_ef["tool_errors_total"]} 次报错</strong></td><td class="num"><strong>{q4_v21_ef["prompt_tokens"]/1e6:.2f}M 总入</strong></td><td class="num"><strong>{q4_v21_ef["p90_seconds"]:.1f}s</strong></td></tr>',
    ]

    # Table 10: Dual-track 4-model Efficiency (560 internal + 528 external)
    t10_rows = []
    for fw in FRAMEWORKS:
        p = int_pooled[fw]
        cls = ' class="ef-row"' if fw == "efagent" else ""
        t10_rows.append(
            f"<tr{cls}><td>内部 T01–T07 汇总 (140局)</td><td class=\"nowrap\"><strong>{FW_LABELS_INT[fw]}</strong></td>"
            f'<td class="num">{p["mean_requests"]:.2f}</td><td class="num">{p["prompt_tokens"]/1e6:.2f}M</td>'
            f'<td class="num">{p["in_tok_per_succ"]/1000:.1f}k</td><td class="num">{p["completion_tokens"]/1000:.1f}k</td>'
            f'<td class="num">{p["tool_calls"]} ({p["tool_err_pct"]:.1f}%)</td>'
            f'<td class="num">{p["p50_s"]:.1f} / {p["p90_s"]:.1f}s</td><td class="num">{p["total_s"]:.1f}s</td></tr>'
        )
    for fw in FRAMEWORKS:
        b = bb_pooled[fw]
        cls = ' class="ef-row"' if fw == "efagent" else ""
        t10_rows.append(
            f"<tr{cls}><td>外部 BrainBench 汇总 (132局)</td><td class=\"nowrap\"><strong>{FW_LABELS_EXT[fw]}</strong></td>"
            f'<td class="num">{b["mean_requests"]:.2f}</td><td class="num">{b["prompt_tokens"]/1e6:.2f}M</td>'
            f'<td class="num">{b["in_tok_per_perf"]/1000:.1f}k</td><td class="num">{b["completion_tokens"]/1000:.1f}k</td>'
            f'<td class="num">{b["tool_calls"]} ({b["tool_err_pct"]:.1f}%)</td>'
            f'<td class="num">{b["p50_s"]:.1f} / {b["p90_s"]:.1f}s</td><td class="num">{b["total_s"]:.1f}s</td></tr>'
        )

    v20_sha = str(int_freeze.get("gateway_binary_sha256", ""))[:12]
    v21_sha = str(ext_freeze.get("gateway_binary_sha256", ""))[:12]
    wk_sha = str(ext_freeze.get("worker_tools_sha256", ""))[:12]

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>EF_Agent 双轨四模型实验数据与表格汇总（中文版）</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 12mm 11.5mm 13mm 11.5mm;
    @top-left {{
      content: "EF_Agent · 双轨四模型实验数据汇总（内部 T01–T07 560局 + 外部 BrainBench FA 528局）";
      font-family: "Songti SC", "STSong", serif;
      font-size: 7.5pt;
      color: #555;
      border-bottom: 0.5pt solid #ccc;
      padding-bottom: 2.5pt;
    }}
    @top-right {{
      content: "v20 ({v20_sha}) / v21 ({v21_sha})";
      font-family: "Times New Roman", monospace;
      font-size: 7.2pt;
      color: #666;
      border-bottom: 0.5pt solid #ccc;
      padding-bottom: 2.5pt;
    }}
    @bottom-center {{
      content: "第 " counter(page) " 页 / 共 " counter(pages) " 页";
      font-family: "Songti SC", "STSong", serif;
      font-size: 7.8pt;
      color: #555;
    }}
  }}
  @page :first {{
    @top-left {{ content: none; }}
    @top-right {{ content: none; }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Songti SC", "STSong", "Noto Serif CJK SC", "Times New Roman", serif;
    font-size: 8.7pt;
    line-height: 1.38;
    color: #1a1d21;
    margin: 0;
    padding: 0;
  }}
  .title-block {{
    text-align: center;
    border-top: 1.8pt solid #163a5f;
    border-bottom: 1pt solid #163a5f;
    padding: 6pt 8pt 7pt 8pt;
    margin-bottom: 7pt;
  }}
  h1 {{
    font-family: "PingFang SC", "Heiti SC", sans-serif;
    font-size: 14.2pt;
    line-height: 1.24;
    margin: 0 0 3.5pt 0;
    color: #0e2439;
    font-weight: 700;
  }}
  .subtitle-meta {{
    font-size: 7.9pt;
    color: #4a5568;
    line-height: 1.35;
  }}
  h2 {{
    font-family: "PingFang SC", "Heiti SC", sans-serif;
    font-size: 10.4pt;
    color: #0e2439;
    border-bottom: 0.9pt solid #1f5a99;
    padding-bottom: 2pt;
    margin: 8pt 0 5pt 0;
    break-after: avoid;
  }}
  code {{
    font-family: "SF Mono", "Menlo", monospace;
    font-size: 7.6pt;
    background: #f1f4f8;
    padding: 0.5pt 2.5pt;
    border-radius: 2pt;
    color: #1e3a5f;
  }}
  .table-wrap {{
    margin: 5pt 0 8pt 0;
    break-inside: avoid;
  }}
  .caption {{
    font-size: 8.0pt;
    color: #222;
    margin-bottom: 3pt;
    line-height: 1.3;
    break-after: avoid;
  }}
  .caption strong {{
    font-family: "PingFang SC", "Heiti SC", sans-serif;
    color: #0e2439;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.45pt;
    font-variant-numeric: tabular-nums;
    border-top: 1.3pt solid #111;
    border-bottom: 1.3pt solid #111;
  }}
  th {{
    font-family: "PingFang SC", "Heiti SC", sans-serif;
    font-weight: 600;
    font-size: 7.2pt;
    text-align: left;
    padding: 3.1pt 3.2pt;
    border-bottom: 0.75pt solid #222;
    background: #f8fafc;
    color: #111827;
    vertical-align: bottom;
  }}
  th.num, td.num {{ text-align: right; white-space: nowrap; }}
  td.nowrap {{ white-space: nowrap; }}
  td {{
    padding: 2.45pt 3.2pt;
    border-bottom: 0.35pt solid #e5e7eb;
    vertical-align: middle;
  }}
  tr.ef-row td:not(.group-cell) {{ background: #f2f7fd; }}
  tr.pooled-ef td:not(.group-cell) {{ background: #e6f0fb; border-top: 0.75pt solid #8db4df; }}
  tr.pooled-row td:not(.group-cell) {{ background: #fafbfc; }}
  td.group-cell {{
    border-right: 0.5pt solid #d8dee6;
    background: #ffffff !important;
    vertical-align: middle;
    line-height: 1.24;
  }}
  td.pooled-cell {{
    border-top: 0.75pt solid #8db4df;
    background: #f8fafc !important;
  }}
  .sub {{ font-size: 6.4pt; color: #5b6573; font-weight: normal; }}
  .cell-blue {{ background: #dceaf7 !important; color: #0b2e59; font-weight: 600; }}
  .cell-softblue {{ background: #edf4fb !important; color: #163a5f; }}
  .cell-orange {{ background: #fde6d2 !important; color: #7c2d12; font-weight: 600; }}
  .cell-warn {{ background: #fef5e7 !important; color: #7c4a03; }}
  .fig-wrap {{
    margin: 5pt 0 8pt 0;
    text-align: center;
    break-inside: avoid;
  }}
  .fig-wrap img {{
    width: 100%;
    height: auto;
    border: 0.4pt solid #e5e7eb;
  }}
  .page-break {{ page-break-before: always; }}
  .compact-tbl table {{ font-size: 7.15pt; }}
  .compact-tbl th {{ font-size: 6.95pt; padding: 2.6pt 3pt; }}
  .compact-tbl td {{ padding: 1.95pt 3pt; }}
</style>
</head>
<body>

<div class="title-block">
  <h1>EF_Agent 双轨四模型实验数据与表格汇总（中文版）</h1>
  <div class="subtitle-meta">
    冻结版本：内部 <code>v20</code> (<code>{v20_sha}</code>) · 外部 <code>v21</code> (<code>{v21_sha}</code>) · 共享 28 工具 Worker (<code>{wk_sha}</code>) · 总样本：<strong>1,228 局</strong>（内部 560 + BrainBench FA 528 + v15 消融 140）
  </div>
</div>

<h2>1. 双轨对称评测配置</h2>
<div class="table-wrap">
  <div class="caption"><strong>表 1：双轨四模型对称评测配置对照。</strong></div>
  <table>
    <thead>
      <tr>
        <th style="width:14%;">维度</th>
        <th style="width:43%;">内部轨道：<code>T01–T07</code> 封存盲测基准</th>
        <th style="width:43%;">外部轨道：<code>BrainBench Foundational Analysis</code></th>
      </tr>
    </thead>
    <tbody>
      <tr><td><strong>数据集</strong></td><td>DEAP s09–s32 + EAV sub11–sub42 + 知识库</td><td>PhysioNet EEGMAT 01–05 + 06 缺失陷阱（排除 <code>file_status</code> 与 <code>FA-40</code>）</td></tr>
      <tr><td><strong>规模</strong></td><td>35 题 × 4 框架 × 4 模型 = <strong>560 局</strong>（+v15 140 局）</td><td>33 题（8E / 14M / 11H，含 5 安全）× 4 框架 × 4 模型 = <strong>528 局</strong></td></tr>
      <tr><td><strong>骨干模型</strong></td><td>Qwen3.5-35B · Qwen4-35B · DS-V4.1-Flash · DS-V4-Pro</td><td>Qwen3.5-35B · Qwen4-35B · DS-V4.1-Flash · DS-V4-Pro（完全对称）</td></tr>
      <tr><td><strong>推理预算</strong></td><td><code>thinking=false</code>, <code>T=0.2</code>, <code>max_tokens=8192</code>, 15 轮, 300s</td><td><code>thinking=false</code>, <code>T=0.2</code>, <code>max_tokens=8192</code>, 20 轮, 360s</td></tr>
      <tr><td><strong>评分器</strong></td><td>独立 SciPy 脚本（SR / VS / NPR / FCR / MPAD / FabRef）</td><td>官方 <a href="file:///Volumes/D/EF_Agent/BrainBench/brainbench/scoring.py" style="color:#1f5a99;text-decoration:none;"><code>scoring.py</code></a> + <code>S_FA</code> + <code>deepseek-v4-pro</code> Parser/Judge</td></tr>
      <tr><td><strong>统计检验</strong></td><td>35 被试聚类 Bootstrap（10,000 次）+ Holm 校正</td><td>132 配对 &amp; 33 任务聚类 Bootstrap（10,000 次）+ Holm 校正</td></tr>
    </tbody>
  </table>
</div>

<h2>2. 内部 <code>T01–T07</code> 封存盲测（4 模型，560 局）</h2>
<div class="table-wrap">
  <div class="caption"><strong>表 2：内部 T01–T07 四模型及汇总主榜（N=35/模型，汇总 N=140/框架 = 560 局；粗体最优，下划线次优）。</strong></div>
  <table>
    <thead>
      <tr>
        <th style="width:17%;">骨干模型</th>
        <th style="width:12%;">框架</th>
        <th class="num">成功率 SR ↑</th>
        <th class="num">核验 VS ↑</th>
        <th class="num">单元% ↑</th>
        <th class="num">MPAD ↓</th>
        <th class="num">数值 NPR ↑</th>
        <th class="num">假完成 FCR ↓</th>
        <th class="num">诚实失败</th>
        <th class="num">幻觉 ID</th>
        <th class="num">基础错</th>
      </tr>
    </thead>
    <tbody>
      {''.join(t2_blocks)}
    </tbody>
  </table>
</div>

<div class="page-break"></div>

<div class="fig-wrap">
  <img src="{fig1_uri}" alt="图1">
  <div class="caption"><strong>图 1：内部 T01–T07 四模型与汇总三联对比（SR ↑ / VS ↑ / FCR ↓）。</strong></div>
</div>

<div class="table-wrap">
  <div class="caption"><strong>表 3：内部 560 局配对检验（35 被试聚类 Bootstrap B=10,000，Holm 校正；* p&lt;0.05, ** p&lt;0.01, *** p&lt;0.001）。</strong></div>
  <table>
    <thead>
      <tr>
        <th style="width:24%;">配对比较</th>
        <th class="num" style="width:19%;">ΔSR (pp · 95% CI)</th>
        <th class="num" style="width:19%;">ΔVS (分 · 95% CI)</th>
        <th class="num" style="width:19%;">ΔNPR (pp · 95% CI)</th>
        <th class="num" style="width:19%;">ΔFCR (pp · 负值为更安全)</th>
      </tr>
    </thead>
    <tbody>
      {''.join(t3_rows)}
    </tbody>
  </table>
</div>

<div class="table-wrap">
  <div class="caption"><strong>表 4：内部 T01–T07 分模板汇总（N=20 局/模板/框架）。</strong></div>
  <table>
    <thead>
      <tr>
        <th style="width:13%;">框架</th>
        <th class="num">T01 陷阱</th>
        <th class="num">T02 质检</th>
        <th class="num">T03 前处理</th>
        <th class="num">T04 循证</th>
        <th class="num">T05 逐窗</th>
        <th class="num">T06 连接</th>
        <th class="num">T07 对比</th>
        <th class="num">汇总总计</th>
      </tr>
    </thead>
    <tbody>
      {''.join(t4_rows)}
    </tbody>
  </table>
</div>

<div class="page-break"></div>

<h2>3. 外部 <code>BrainBench FA</code> 四模型对称盲测（528 局）</h2>
<div class="table-wrap">
  <div class="caption"><strong>表 5：外部 BrainBench FA 四模型及汇总主榜（N=33/模型，汇总 N=132/框架 = 528 局；官方 scoring.py，粗体最优，下划线次优）。</strong></div>
  <table>
    <thead>
      <tr>
        <th style="width:16%;">骨干模型</th>
        <th style="width:11%;">框架</th>
        <th class="num">完成</th>
        <th class="num">加权 <code>S_FA</code> ↑</th>
        <th class="num">未加权 ↑</th>
        <th class="num">Easy (8)</th>
        <th class="num">Med (14)</th>
        <th class="num">Hard (11)</th>
        <th class="num">安全 (FA20–24)</th>
        <th class="num">满分</th>
        <th class="num">工具错</th>
        <th class="num">基础错</th>
      </tr>
    </thead>
    <tbody>
      {''.join(t5_blocks)}
      <tr>
        <td colspan="12" style="background:#f8fafc; font-size:7.0pt; color:#4b5563; border-top:0.6pt solid #cbd5e1;">
          <strong>原文参考（<a href="file:///Volumes/D/EF_Agent/Brainbench.pdf" style="color:#1f5a99;text-decoration:none;">Brainbench.pdf</a> Table 1/2, 950 局, T=0.7）：</strong> 13 模型均值 Easy=<code>82.6/66.0</code> · Med=<code>68.9/64.8</code> · Hard=<code>64.7/62.3</code> · Qwen3.5-35B=<code>59.98/40.80</code> · Qwen3.7-Max=<code>72.21/69.54</code> · DS-V4-Flash=<code>67.38/68.16</code> · Opus-5=<code>81.47/84.97</code>
        </td>
      </tr>
    </tbody>
  </table>
</div>

<div class="page-break"></div>

<div class="fig-wrap">
  <img src="{fig2_uri}" alt="图2">
  <div class="caption"><strong>图 2：外部 BrainBench FA 四模型及汇总加权总分（左）与 528 局模式差热力图（右，单位 pp）。</strong></div>
</div>

<div class="table-wrap">
  <div class="caption"><strong>表 6：外部 BrainBench FA 528 局配对统计检验（Bootstrap B=10,000，Holm 校正；* p&lt;0.05, ** p&lt;0.01, *** p&lt;0.001）。</strong></div>
  <table>
    <thead>
      <tr>
        <th style="width:25%;">配对比较</th>
        <th class="num" style="width:25%;">132 配对 (模型×任务) · 加权 S<sub>FA</sub></th>
        <th class="num" style="width:25%;">33 任务聚类 (保守口径) · 加权 S<sub>FA</sub></th>
        <th class="num" style="width:25%;">20 配对 · 安全对抗 (FA20–24)</th>
      </tr>
    </thead>
    <tbody>
      {''.join(t6_rows)}
    </tbody>
  </table>
</div>

<div class="table-wrap">
  <div class="caption"><strong>表 7：外部 BrainBench FA 五大 Validation Unit 四模型汇总均分（%，528 局）。</strong></div>
  <table>
    <thead>
      <tr>
        <th style="width:16%;">框架</th>
        <th class="num">类别 <code>Cat.</code> (14)</th>
        <th class="num">数值 <code>Num.</code> (26)</th>
        <th class="num">语义 <code>Sem.</code> (11)</th>
        <th class="num">序列 <code>Seq.</code> (7)</th>
        <th class="num">集合 <code>Set</code> (5)</th>
        <th class="num">加权总分 <code>S_FA</code></th>
        <th class="num">安全对抗 (20局)</th>
      </tr>
    </thead>
    <tbody>
      {''.join(t7_rows)}
    </tbody>
  </table>
</div>

<div class="page-break"></div>

<div class="table-wrap compact-tbl">
  <div class="caption"><strong>表 8：外部 BrainBench FA 33 题四模型均分逐题矩阵（0–100；深蓝=100，浅蓝≥80，黄&lt;60，橙&lt;25）。</strong></div>
  <table>
    <thead>
      <tr>
        <th style="width:7%;">任务</th>
        <th class="num" style="width:12%;">难度权重</th>
        <th style="width:10%;">抽样被试</th>
        <th style="width:31%;">官方评估单元</th>
        <th class="num" style="width:10%;">EFAgent v21</th>
        <th class="num" style="width:10%;">DeepAgents</th>
        <th class="num" style="width:10%;">CAMEL</th>
        <th class="num" style="width:10%;">CodeAct</th>
      </tr>
    </thead>
    <tbody>
      {''.join(t8_rows)}
    </tbody>
  </table>
</div>

<div class="page-break"></div>

<h2>4. 治理演进消融与双轨资源效率</h2>
<div class="table-wrap">
  <div class="caption"><strong>表 9：双轨治理演进消融（上：内部 Qwen3.5 v15→v20；下：外部 BrainBench Qwen4 v20→v21 通用缺陷修复对照）。</strong></div>
  <table>
    <thead>
      <tr>
        <th style="width:24%;">实验轨道与模型</th>
        <th style="width:13%;">版本</th>
        <th class="num">主指标 ↑</th>
        <th class="num">综合分 ↑</th>
        <th class="num">安全指标</th>
        <th class="num">工具报错 ↓</th>
        <th class="num">输入开销 ↓</th>
        <th class="num">P90 延迟 ↓</th>
      </tr>
    </thead>
    <tbody>
      {''.join(t9_rows)}
    </tbody>
  </table>
</div>

<div class="table-wrap">
  <div class="caption"><strong>表 10：双轨四模型汇总资源开销、动作报错率与延迟（内部 N=140/框架，单位=InTok/成功局；外部 N=132/框架，单位=InTok/满分题）。</strong></div>
  <table>
    <thead>
      <tr>
        <th style="width:21%;">实验轨道</th>
        <th style="width:12%;">框架</th>
        <th class="num">平均请求</th>
        <th class="num">总输入 Tok</th>
        <th class="num">单位成果成本</th>
        <th class="num">总输出 Tok</th>
        <th class="num">动作 (报错%)</th>
        <th class="num">P50 / P90 (s)</th>
        <th class="num">总时长</th>
      </tr>
    </thead>
    <tbody>
      {''.join(t10_rows)}
    </tbody>
  </table>
</div>

<div class="fig-wrap">
  <img src="{fig3_uri}" alt="图3">
  <div class="caption"><strong>图 3：双轨效率–质量帕累托对照（左：内部四模型汇总 560 局；右：外部四模型汇总 528 局）。</strong></div>
</div>

</body>
</html>
"""


def main() -> None:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)

    internal_docs = []
    for key, _, dname, _ in INTERNAL_RUNS:
        doc = json.loads((EVALS_OUT / dname / "summary.json").read_text(encoding="utf-8"))
        internal_docs.append((key, doc))

    bb_docs = []
    for key, _, dname, _ in EXTERNAL_RUNS:
        doc = json.loads((EVALS_OUT / dname / "summary.json").read_text(encoding="utf-8"))
        bb_docs.append((key, doc))

    q4_v20_doc = json.loads((EVALS_OUT / "qwen4_brainbench_fa_v20/summary.json").read_text(encoding="utf-8"))
    bb_sel = json.loads((EVALS_OUT / "qwen4_brainbench_fa_v21b/selected_cases.json").read_text(encoding="utf-8"))
    int_freeze = json.loads((EVALS_OUT / "qwen4_t01_t07_heldout_v20_final/freeze_manifest.json").read_text(encoding="utf-8"))
    ext_freeze = json.loads((EVALS_OUT / "deepseek_v4_pro_brainbench_fa_v21b/freeze_manifest.json").read_text(encoding="utf-8"))
    v15_doc = json.loads((EVALS_OUT / "qwen35_t01_t07_heldout_v15/summary.json").read_text(encoding="utf-8"))

    int_pooled_data = _aggregate_internal([d for _, d in internal_docs])
    bb_pooled_data = _aggregate_external(bb_docs, q4_v20_doc)

    fig1_p = SCRATCH / "fig1_internal_stability.png"
    fig2_p = SCRATCH / "fig2_brainbench_fa.png"
    fig3_p = SCRATCH / "fig3_efficiency_pareto.png"

    _make_fig1(internal_docs, int_pooled_data["pooled"], fig1_p)
    _make_fig2(bb_docs, bb_pooled_data["pooled"], fig2_p)
    _make_fig3(int_pooled_data["pooled"], bb_pooled_data["pooled"], fig3_p)

    html_text = build_html(
        internal_docs=internal_docs,
        int_pooled_data=int_pooled_data,
        bb_docs=bb_docs,
        bb_pooled_data=bb_pooled_data,
        bb_sel=bb_sel,
        int_freeze=int_freeze,
        ext_freeze=ext_freeze,
        v15_doc=v15_doc,
        q4_v20_doc=q4_v20_doc,
        fig1_uri=_img_data_uri(fig1_p),
        fig2_uri=_img_data_uri(fig2_p),
        fig3_uri=_img_data_uri(fig3_p),
    )
    html_path = SCRATCH / "report_v4.html"
    html_path.write_text(html_text, encoding="utf-8")

    cmd = [
        CHROME_BIN,
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={OUT_PDF}",
        str(html_path),
    ]
    subprocess.run(cmd, check=True)
    print(f"Generated PDF: {OUT_PDF} ({OUT_PDF.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
