"""Generate the GLOBECOM evaluation figures from recorded 50-user results."""
from pathlib import Path
import argparse, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

repo = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--results",type=Path,default=repo/"data/paper50/full_matlab_results.json")
parser.add_argument("--output-dir",type=Path,default=repo/"data/reruns/paper50_figures")
parser.add_argument("--verify-pdf",action="store_true",help="Require PyMuPDF and inspect the generated PDF fonts/pages.")
args=parser.parse_args()
paper=args.output_dir
if paper.resolve() == (repo/"data/paper50").resolve() or (repo/"data/paper50").resolve() in paper.resolve().parents:
    parser.error("Do not overwrite the frozen paper figures.")
result_path=args.results
data = json.loads(result_path.read_text(encoding="utf-8"))
assert data["complete"] and data["config"]["users_per_slice"]==10
assert len(data["records"])==75 and all(r["validated_feasible"] for r in data["records"])
assert all(sum(r["method"]==m for r in data["records"])==15 for m in ["B1","B2","B3","proposed_coarse","proposed_exact"])
try:
    font=font_manager.findfont(font_manager.FontProperties(family="Times New Roman"),fallback_to_default=False)
    exact_font=True
except ValueError:
    font=font_manager.findfont(font_manager.FontProperties(family="DejaVu Serif"))
    exact_font=False
    print("Times New Roman unavailable; using DejaVu Serif. Install Times New Roman for identical typography.")
print("Font:",font)
from analysis import figures as mod
four=["B1","B2","B3","proposed_coarse"]
five=four+["proposed_exact"]
# Generate the paper comparison and the complete five-method comparison.
primary=paper/"figures"
expanded=paper/"figures_all_methods"
for target,methods in [(primary,four),(expanded,five)]:
    target.mkdir(parents=True,exist_ok=True)
    files=mod.generate_all_figures(str(result_path),str(target),verbose=False,methods=methods)
    assert len(files)==10,(target,files)
    for f in files:
        f=Path(f)
        f.replace(f.with_name(f.name.replace("full_matlab_","",1)))
    # Total orchestration computation time, not solver-only runtime:
    # Use the full computation time and the epoch deadline.
    group=mod._group_by_method([r for r in data["records"] if r["method"] in methods])
    m,epochs,series=mod._epoch_series(group,"total_time_s")
    mod._setup_style()
    fig,ax=plt.subplots(figsize=(mod.W_COL,2.10))
    mod._draw_epoch_lines(ax,m,epochs,series)
    ticks=[ep+1 for ep in epochs]
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Total runtime (s)")
    ax.set_xlim(epochs[0]+.5,epochs[-1]+1.5)
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) if t%2==1 else "" for t in ticks],fontsize=6.5)
    ax.axhline(60,color="#555555",lw=.7,linestyle=":",label="_nolegend_")
    ax.text(.02,60,"60-s deadline",transform=ax.get_yaxis_transform(),ha="left",va="bottom",fontsize=7,color="#555555")
    ax.grid(True)
    ax.set_ylim(top=max(60,max(r["total_time_s"] for recs in group.values() for r in recs))*(1.85 if len(m)==4 else 2.05))
    ax.legend(loc="upper right",ncol=1,fontsize=8)
    if 0 in epochs:
        ax.annotate("cold\nstart",xy=(1,0),xycoords=("data","axes fraction"),xytext=(1,-.22),textcoords=("data","axes fraction"),ha="center",fontsize=7,color="#555555",arrowprops=dict(arrowstyle="->",lw=.5,color="#555555"))
    mod._save(fig,str(target/"fig_total_runtime_epochs.pdf"))

# Optional rendered PDF inspection; ordinary regeneration does not need PyMuPDF.
if args.verify_pdf:
    import fitz
    report=[]
    for target in (primary,expanded):
        for file in sorted(target.glob("*.pdf")):
            with fitz.open(file) as doc:
                assert len(doc)==1
                pg=doc[0]
                spans=[s for b in pg.get_text("dict")["blocks"] if "lines" in b for l in b["lines"] for s in l["spans"] if s["text"].strip()]
                fonts=sorted({s["font"] for s in spans})
                if exact_font:
                    assert any("TimesNewRoman" in f for f in fonts),(file,fonts)
                pix=pg.get_pixmap(matrix=fitz.Matrix(1.5,1.5),alpha=False)
                assert pix.width>100 and pix.height>100
                report.append({"file":str(file.relative_to(paper)),"fonts":fonts,"font_sizes":sorted({round(s["size"],2) for s in spans}),"bytes":file.stat().st_size})
    (paper/"figure_verification.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("VERIFIED",len(report),"PDFs")
print("Generated",sum(len(list(t.glob("*.pdf"))) for t in (primary,expanded)),"PDF figures")
