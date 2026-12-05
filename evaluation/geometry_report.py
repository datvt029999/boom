"""Render the controlled pilot handoff from measured files, also for an interrupted run."""
import csv
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from artifacts import Run, file_hash
from evaluation.plots import plots
from evaluation.audit import audit_pools, audit_traces


def render(run):
    """Read persisted metrics after the timer stops; retain failures, missing endpoints and censoring."""
    def read_json(name):
        p = run.file(name,"json")
        return json.loads(p.read_text()) if p.exists() else {}
    def read_csv(name):
        p = run.file(name,"csv")
        if not p.exists():
            return []
        with p.open(newline="",encoding="utf-8") as f:
            return list(csv.DictReader(f))
    cfg = yaml.safe_load(run.file("resolved_config","yaml").read_text())
    status = read_json("status")
    gate = read_json("representation_gate")
    summary = read_json("controlled_summary")
    manifest = read_json("dataset_manifest")
    env = read_json("environment")
    lines = ["# ELASTIC-CO controlled geometry pilot","",
        f"Run `{run.path.name}`. Status **{status['status']}**. Measured elapsed time {status['elapsed_seconds']:.2f} s.",
        "", "Does a trace-normalized local covariance improve search with the same representation, decoder and compute budget?",
        "",f"CPU TSP{cfg['problem']['size']}, training seed {cfg['experiment']['seed']}. "
        f"Hardware {env.get('cpu')}, PyTorch {env.get('versions',{}).get('torch')}, "
        f"{env.get('torch_threads')} intra-op threads, {env.get('interop')} inter-op. "
        "Training and teacher costs are offline. The search timer includes initialization, encoding, metric, Cholesky, repair, refinement and objective.",
        "","## Data and training",""]
    for split,meta in manifest.get("splits",{}).items():
        lines.append(f"- {split}: {meta['count']} instances, {meta['valid_neighbors']} valid neighbors, "
                     f"{meta['positive_neighbors']} improving neighbors, {meta['seconds']:.2f} s to generate.")
    if gate:
        lines += ["",f"Representation gate **{gate['status']}** on {len(gate['paired'])} validation instances. "
                  f"Within-instance paired F1 gain {gate['mean_f1_delta']:.5f}, BCE reduction {gate['mean_bce_reduction']:.5f}. "
                  f"Normalized effective rank {gate['normalized_rank']:.2f} across {gate['samples']} distinct anchor observations."]
    if run.file("best_val","pt").exists():
        state = torch.load(run.file("best_val","pt"),weights_only=False,map_location="cpu")
        rep = torch.load(state["representation_path"],weights_only=False,map_location="cpu")
        val = read_csv("val_geometry")
        lines += ["",f"Stage 1 completed {state['rep_steps']} reconstruction updates. Minimum validation BCE "
                  f"selected update {rep['selected_update']}. Stage 2 completed {state['geo_steps']} metric-only updates "
                  f"using {read_json('train_cache_manifest').get('valid','cached')} valid frozen training anchors. "
                  f"Selected update {state['selected_update']}, validation KL {state['val_kl']:.5f}. "
                  + (f"Isotropic KL {float(val[-1]['iso_kl']):.5f}." if val else ""),
                  "",f"Selected model SHA-256 `{file_hash(run.file('best_val','pt'))}`. "
                  f"Representation SHA-256 `{state['representation_sha256']}`."]
    if summary:
        if run.file("search_trace","jsonl").exists():
            with np.load(manifest["splits"]["val"]["path"]) as val_data:
                audit = audit_traces(run,val_data["coords"])
            run.json("audit",dict(pools=audit_pools(manifest),search=audit))
            lines += ["",f"Independent audit checked all cached tour costs and {audit['records']} final "
                      f"search tours across {audit['paired_initial_states']} shared initial states."]
        lines += ["","## Paired search outcomes","",
            f"{summary['instances']} {summary['split']} instances. Shared sigma {summary['sigma']:g} selected by "
            "isotropic validation utility on the preregistered grid. Fixed parents use the same standard normals across modes. "
            "Direction utility is a fraction of incumbent cost. Fixed-budget RI differences are percentage points.",
            "","| Effect, learned minus control | Mean difference | 95% paired CI | Wins / ties / losses |",
            "|---|---:|---|---|"]
        for key,title in (("H1_utility_difference","H1 utility vs isotropic"),("H2_RI_difference_pp","H2 RI at 128 proposals"),
                    ("H3_RI_difference_pp","H3 RI at 1 second"),("H4_shuffled_difference","H4 utility vs shuffled")):
            x=summary.get(key,{})
            if x.get("estimate") is not None:
                lines.append(f"| {title} | {x['estimate']:.6g} | [{x['low']:.6g}, {x['high']:.6g}] | "
                             f"{x['wins']} / {x['ties']} / {x['losses']} |")
        lines += ["","| Budget | Method | 1% target hits | Mean capped cost |",
                  "|---|---|---:|---:|"]
        for kind in ("candidate","time"):
            for mode in ("isotropic","full_geometry"):
                x=summary.get(kind+"_"+mode)
                if x:
                    lines.append(f"| {kind} | {mode} | {round(x['runs']*x['hit_rate'])}/{x['runs']} | {x['mean_capped_cost']:.4f} |")
        h3 = summary.get("H3_RI_difference_pp",{})
        if h3.get("low") is not None:
            if h3["low"]>0:
                decision="The paired interval favors learned geometry at one second in this validation pilot."
            elif h3["high"]<0:
                decision="The paired interval favors isotropic search at one second in this validation pilot."
            else:
                decision="The paired interval at one second includes zero. This pilot does not establish a wall-clock advantage."
            lines += ["",decision+" Uncertainty is conditional on this training seed. Validation was also used for model selection "
                      "and calibration. Held-out performance and variation across training seeds remain unmeasured."]
    oracle=read_csv("oracle_effect")
    if oracle:
        lines += ["","## Independent teacher diagnostic","",
                  "| Sigma | Matched anchors | Oracle minus isotropic utility | 95% paired CI |","|---:|---:|---:|---|"]
        for r in oracle:
            lines.append(f"| {r['sigma']} | {r['pairs']} | {r['estimate']} | [{r['low']}, {r['high']}] |")
    if "fit_and_gate_seconds" in status:
        lines += ["","## Measured offline effort","",
                  f"Pool preparation took {status['pool_seconds']:.2f} s. Training, cache, gate and teacher "
                  f"diagnostics together took {status['fit_and_gate_seconds']:.2f} s. The oracle substage accounted for "
                  f"{status.get('oracle_seconds',0.):.2f} s of that total."]
    if status.get("error"):
        lines += ["","## Recorded failure","","```text",status["error"],"```"]
    lines += ["","## Reproduction and measurements","",
        "From the package directory run `python -m pytest -q tests` and "
        "`python smoke.py --config configs/geometry_smoke.yaml --split val --pilot`. "
        "Each run records its environment, configuration, operator counts, exact costs and selection fingerprints.",
        ""]
    for name,ext,label in (("resolved_config","yaml","Configuration"),("dataset_manifest","json","Pool fingerprints"),
        ("train","jsonl","Updates"),("representation_gate","json","Representation gate"),("best_val","pt","Selected model"),
        ("calibration","csv","Isotropic sigma grid"),("eval_locked","yaml","Validation lock"),
        ("paired_budgets","csv","Paired budget curves"),("time_to_target","csv","Censored targets"),
        ("search_trace","jsonl","Measured search traces"),("direction_results","csv","Fixed-parent diagnostics")):
        p=run.file(name,ext)
        if p.exists():
            lines.append(f"- [{label}]({p.name})")
    text="\n".join(lines)+"\n"
    (run.path/"REPORT.md").write_text(text,encoding="utf-8")
    run.file("REPORT","md").write_text(text,encoding="utf-8")


def plot_saved(run):
    """Regenerate budget, target and stage plots without rerunning a timed solve."""
    def rows(name):
        with run.file(name,"csv").open(newline="") as f:
            return [{**r,"cap":float(r["cap"]),"post_cap":int(r["post_cap"]),
                    **({"quality_pct":float(r["quality_pct"]) if r["quality_pct"] else None} if "quality_pct" in r else
                    {"target_pct":float(r["target_pct"]),"hit":r["hit"]=="True","hit_at":float(r["hit_at"]) if r["hit_at"] else None})} for r in csv.DictReader(f)]
    traces = [json.loads(s) for s in run.file("search_trace","jsonl").read_text().splitlines()]
    plots(run,rows("fixed_budget"),rows("time_to_target"),traces,[],1.,post_cap=2,effort_label="Started proposals")


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    run=Run(args.run)
    render(run)
    if run.file("search_trace","jsonl").exists():
        plot_saved(run)
