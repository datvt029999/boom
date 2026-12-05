import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plots(run,fixed,hits,profiles,direction,primary,*,post_cap=5,effort_label="Issued proposals"):
    def save(fig,name):
        fig.tight_layout()
        fig.savefig(run.file(name,"png"),dpi=150)
        plt.close(fig)
    for kind,label,name in (("candidate",effort_label,"gap_vs_evals"),("time","Inclusive seconds","gap_vs_time")):
        subset = [r for r in fixed if r["budget_kind"]==kind and r["post_cap"]==post_cap and r["quality_pct"] is not None]
        if not subset:
            continue
        fig,ax = plt.subplots(figsize=(8,4.5))
        for mode in sorted({r["mode"] for r in subset}):
            data = [r for r in subset if r["mode"]==mode]
            caps = sorted({r["cap"] for r in data})
            ax.plot(caps,[np.mean([r["quality_pct"] for r in data if r["cap"]==cap]) for cap in caps],
                    marker=".",label=mode)
        ax.set(xlabel=label,ylabel="Mean cost change from initialization (%)" if subset[0]["quality_basis"]==
               "relative_to_initial" else "Mean reference gap (%)")
        ax.legend(fontsize=7)
        save(fig,name)
    if hits:
        fig,axes = plt.subplots(1,2,figsize=(10,4))
        for ax,kind in zip(axes,("time","candidate")):
            subset = [r for r in hits if r["budget_kind"]==kind and r["post_cap"]==post_cap and r["target_pct"]==primary]
            for mode in sorted({r["mode"] for r in subset}):
                data = [r for r in subset if r["mode"]==mode]
                points = sorted(r["hit_at"] for r in data if r["hit"])
                ax.step([0,*points,data[0]["cap"]],[0,*((np.arange(len(points))+1)/len(data)),len(points)/len(data)],
                        where="post",label=mode)
            ax.set(xlabel="Inclusive seconds" if kind=="time" else effort_label,ylabel="Fraction reaching target",
                   ylim=(-.02,1.02),title=f"{primary:g}% target")
        axes[-1].legend(fontsize=7)
        save(fig,"target_hit_ecdf")
    if direction:
        fig,axes = plt.subplots(1,2,figsize=(11,4))
        for ax,post in zip(axes,(0,5)):
            subset = [r for r in direction if r["post_cap"]==post and r["experiment"]=="direction"]
            for mode in sorted({r["mode"] for r in subset}):
                qs = [1,4,8,16,32]
                ax.plot(qs,[100*np.mean([r["best_imp"] for r in subset if r["mode"]==mode and r["q"]==q])
                            for q in qs],label=mode)
            ax.set(xlabel="Proposals from fixed parent",ylabel="Mean best improvement (%)",title=f"2-opt cap {post}")
        axes[-1].legend(fontsize=7)
        save(fig,"best_imp_vs_q")
    subset = [r for r in profiles if r["budget_kind"]=="candidate" and r["post_cap"]==post_cap]
    if subset:
        fig,ax = plt.subplots(figsize=(9,5))
        modes = sorted({r["mode"] for r in subset})
        bottom = np.zeros(len(modes))
        for key in ("features","init","instance","solution","metric","sample","film","score","repair","local","objective","other"):
            times = np.array([np.mean([r["stages"].get(key,0.) for r in subset if r["mode"]==mode]) for mode in modes])
            ax.barh(modes,times,left=bottom,label=key)
            bottom += times
        ax.set_xlabel("Mean inclusive seconds per fixed-budget solve")
        ax.legend(fontsize=7,ncols=3)
        save(fig,"runtime_breakdown")
