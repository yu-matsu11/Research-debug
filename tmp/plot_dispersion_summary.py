import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
p=Path("seminar/research_progress/2026-11-30/dispersion_projection")
def read(name):
    with (p/name).open() as f:
        return list(csv.DictReader(f))
rows=read("metrics.csv")
aligned={(r["case"],r["method"]):r["phase_aligned_relative_error"] for r in read("phase_aligned_error.csv")}
dw=read("delta_w_metrics.csv")
labels=[f'{r["input_deg"]} to {r["target_deg"]}' for r in dw]
fig,axes=plt.subplots(3,2,figsize=(12,10),layout="constrained")
for ax,key,title in zip(axes.flat,["psnr_db","ssim","complex_relative_error","aligned","out_of_band_fraction","dw"],["Amplitude PSNR (dB)","Amplitude SSIM","Complex relative error","Complex error after global phase alignment","Out-of-band references (%)","Longitudinal frequency error (1/mm)"]):
    if key=="dw":
        for field,name in [("max_abs_per_mm","Max absolute"),("rms_per_mm","RMS")]:
            ax.plot(labels,[float(r[field]) for r in dw],"o-",label=name)
    else:
        for m,name in [("carrier","Carrier baseline"),("eq14","Eq. (14)"),("projected","New method")]:
            rr=[r for r in rows if r["method"]==m]
            vals=[float(aligned[r["case"],m] if key=="aligned" else r[key]) for r in rr]
            if key=="out_of_band_fraction": vals=[100*v for v in vals]
            offset=.24*["carrier","eq14","projected"].index(m)-.24
            ax.bar([i+offset for i in range(len(labels))],vals,width=.23,label=name)
        ax.set_xticks(range(len(labels)),labels)
        if key=="psnr_db":
            ax.set_ylim(0,40)
            ax.text(.02,.96,"Zero-rotation scores exceed 217 dB; bars clipped",transform=ax.transAxes,va="top",fontsize=8)
    ax.set_title(title)
    ax.set_xlabel("Input to target angle (deg)")
    ax.grid(axis="y",alpha=.25)
    ax.legend(fontsize=8,loc="best")
fig.savefig(p/"evaluation_summary.png",dpi=180)
