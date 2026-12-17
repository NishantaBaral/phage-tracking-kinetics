"""Render the shareable scientific report from aggregate tables and the illustrative demo."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.transforms import Bbox

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"figures"
INK,TEAL,RUST,SLATE,PALE,LINE = "#112f46","#007970","#b44f21","#465f72","#e1f3ef","#d9e4e8"
mpl.rcParams.update({"pdf.fonttype":42, "font.family":"DejaVu Sans","axes.spines.top":False,
                     "axes.spines.right":False,"axes.spines.left":False,"axes.spines.bottom":False,
                     "axes.labelcolor":SLATE,"xtick.color":SLATE,"ytick.color":SLATE,
                     "axes.axisbelow":True,"font.size":10,"text.color":INK})
W,H=612,792


def read(name):
    if name in ("hmm", "network"):
        file = "comparison.csv" if name == "hmm" else "network.csv"
        return pd.read_csv(ROOT/"experiments"/"results"/file)
    return pd.read_csv(ROOT/"results"/(name+".csv"))


def text(x,y,s,size=10.5,color=INK,bold=False,align="left",serif=False):
    fig.text(x/W,1-y/H,s,va="top",ha=align,linespacing=1.4,fontsize=size,color=color,
             weight="bold" if bold else "normal",family="DejaVu Serif" if serif else "DejaVu Sans")


def axis(x,y,w,h):
    ax=fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])
    ax.tick_params(length=0,labelsize=9,pad=5)
    return ax


def rule(y):
    fig.add_artist(mpl.lines.Line2D([40/W,572/W],[1-y/H]*2,transform=fig.transFigure,color=LINE,lw=1))


def title(y,s):
    text(40,y,s,13,bold=True)


def note(y,s):
    text(40,y,s,9.3,SLATE)


def begin(n,label,heading,intro):
    global fig
    fig=plt.figure(figsize=(W/72,H/72),facecolor="white")
    text(40,28,"PHAGE TRACKING    /    "+label,8.8,TEAL,True)
    text(572,28,"17 DEC 2026   /   BASELINE",8.8,SLATE,True,"right")
    rule(50)
    text(40,67,heading,22,INK,True,serif=True)
    text(40,110,intro,10.9)
    rule(745)
    text(40,757,"SINGLE-PARTICLE TRACKING     /     HACKATHON REPORT",8,SLATE,True)
    text(572,757,f"{n:02d}    /    06",8,TEAL,True,"right")


def crop(name,top,bottom):
    fig.savefig(OUT/(name+".png"),dpi=240,bbox_inches=Bbox.from_extents(26/72,(H-bottom)/72,586/72,(H-top)/72))


def finish(pdf):
    fig.canvas.draw()
    for label in fig.texts:
        box=label.get_window_extent(fig.canvas.get_renderer())
        if box.x1 > fig.bbox.width*582/W or box.x0 < fig.bbox.width*27/W:
            raise ValueError(label.get_text())
    pdf.savefig(fig)
    plt.close(fig)


def demo():
    raw=(OUT/"demo.html").read_text().split('type="application/json">')[1].split('</script>')[0]
    tracks=next(iter(json.loads(raw).values()))
    return [np.array(c) for c in max(tracks.values(),key=lambda t:len(t[0]))]


def first(pdf):
    a=read("count_accuracy").iloc[0]
    begin(1,"OVERVIEW","Counting bonds from motion",
          "A phage held by more bonds tends to move more slowly. We use its recorded positions\n"
          "to infer a count at every observation, then estimate four parameters for each movie.")
    f,k,g,p,x,y=demo()
    title(169,"From a particle path to an estimated bond count")
    for left,label in [(41,"01   Position"),(206,"02   Inference"),(392,"03   Counts")]:
        text(left,202,label,10,TEAL,True)
    ax=axis(41,230,119,94)
    ax.set_aspect("equal")
    ax.axis("off")
    for seg in np.split(np.arange(len(f)),np.where(np.diff(f)>1)[0]+1):
        ax.plot(x[seg],y[seg],color=INK,lw=.95)
    ax.scatter([x[0],x[-1]],[y[0],y[-1]],s=28,c=[TEAL,RUST],zorder=4)
    ax=axis(202,222,128,108)
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis("off")
    for j in range(3):
        for i in range(3):
            u,v=.14+i*.36,.18+j*.32
            col=[TEAL,INK,RUST][j]
            ax.add_patch(Circle((u,v),.073,facecolor=col,alpha=.2+.79*(j==[0,1,1][i])))
            if i<2:
                for q in range(max(0,j-1),min(3,j+2)):
                    ax.plot([u,u+.36],[v,.18+q*.32],lw=1.7 if (j,q)==[(0,1),(1,1)][i] else .8,
                            color=TEAL if (j,q)==[(0,1),(1,1)][i] else LINE,zorder=-1)
    for x0 in [166,346]:
        text(x0,263,"→",19,SLATE)
    ax=axis(400,231,164,91)
    ax.set(xticks=[],yticks=[1,3,6],ylim=(.5,6.5))
    ax.grid(axis="y",color=LINE)
    for z,c in [(k,INK),(g,RUST)]:
        full=np.full(f[-1]-f[0]+1,np.nan)
        full[f-f[0]]=z
        ax.plot(full,drawstyle="steps-mid",color=c,lw=1.25 if c==INK else 1.6)
    text(41,337,"Observed x and y",9,SLATE)
    text(206,337,"Hidden Markov model",9,SLATE)
    text(392,337,"True",9,INK,True)
    text(425,337,"and",9,SLATE)
    text(448,337,"estimated",9,RUST,True)
    text(504,337,"over time",9,SLATE)
    note(365,"The path and count traces show one simulated particle. The middle diagram illustrates possible states.")
    crop("overview",156,389)
    rule(399)
    for xx,metric,caption in [(40,f"{a.exact:.1%}","Exact count"),(220,f"{a.within_one:.1%}","Within one bond"),
                              (399,f"{a.mae:.3f}","Mean absolute error")]:
        text(xx,423,metric,26,TEAL,True)
        text(xx,461,caption,10.2,INK,True)
    note(493,"Measured on 1,109,999 observations in three labeled six-site movies with one second between frames.\n"
             "We used all three movies during development and rotated the movie held out for scoring.")
    title(552,"What changed the result")
    text(40,583,"Allowing individual particles to move at different speeds raised accuracy from\n"
                "49.1% to 56.1%. The HMM selects the most probable count at each position using\n"
                "the whole track, including observations on both sides of missing frames.")
    title(656,"What the submission covers")
    text(40,684,"All 150 movies have count and rate estimates. The organizers hold the answers for\n"
                "these movies, so the 56.1% result applies only to the three labeled examples.")
    finish(pdf)


def model(pdf):
    begin(2,"MODEL","How the model reads a track",
          "At each observation the hidden state is the number of bonds. Steps of different\n"
          "sizes provide evidence for each count. The HMM weighs the possible sequences.")
    title(174,"A particle can gain or lose a bond")
    ax=axis(40,216,532,102)
    ax.set(xlim=(-.55,6.55),ylim=(-.68,.68),aspect="equal")
    ax.axis("off")
    for j in range(7):
        ax.add_patch(Circle((j,0),.26,facecolor=PALE if j else "#e8edf1"))
        ax.text(j,0,str(j),fontsize=13,ha="center",va="center",color=TEAL if j else SLATE,weight="bold")
        if j==6:continue
        for d,c in [(1,TEAL),(-1,RUST)]:
            if j==0 and d==1:continue
            u,v=(j+.26,j+.74) if d==1 else (j+.74,j+.26)
            ax.add_patch(FancyArrowPatch((u,.105*d),(v,.105*d),arrowstyle="-|>",mutation_scale=10,
                                         color=c,lw=1.3))
    ax.text(0,-.48,"Track ends",ha="center",va="center",size=9,color=SLATE)
    ax.text(3.5,.52,"Gain one bond",ha="center",color=TEAL,weight="bold")
    ax.text(3.5,-.52,"Lose one bond",ha="center",color=RUST,weight="bold")
    note(332,"The diagram shows six sites. The same chain extends to 18. Zero ends a track and is never a submitted\n"
             "count. Several changes can occur between two observations.")
    crop("states",161,377)
    title(393,"What the positions tell us")
    text(40,421,"A Brownian step varies randomly even when the number of bonds stays fixed.\n"
                "The model lets mobility fall as the count rises and allows a different baseline\n"
                "mobility for each particle. A forward and backward pass combines these clues.")
    title(501,"Why the final model uses individual speeds")
    scores=read("hmm").set_index("method")
    network=read("network")
    nn=network.loc[network.method.eq("Neural HMM"),"exact_accuracy"]
    labels=["Doob decoder","HMM with shared speed","Neural HMM, best of two runs","HMM with individual speeds"]
    vals=[scores.loc["Doob (Phase 0)","exact_accuracy"],scores.loc["HMM, refit, no particle spread","exact_accuracy"],
          nn.max(),scores.loc["HMM, refit","exact_accuracy"]]
    ax=axis(207,535,352,114)
    ax.set(xlim=(0,.69),xticks=[],yticks=range(4),yticklabels=labels,ylim=(3.5,-.5))
    ax.barh(range(4),vals,color=[SLATE,SLATE,SLATE,TEAL],height=.55)
    for j,v in enumerate(vals):ax.text(v+.012,j,f"{v:.1%}",va="center",weight="bold")
    note(670,"Pooled exact accuracy across three held-out rotations. The two neural fits scored 48.3% and 44.8%.\n"
             "Most of the loss came from one movie. With only two training movies per fold, generalization is uncertain.")
    crop("models",488,717)
    finish(pdf)


def errors(pdf):
    begin(3,"VALIDATION","Six bonds often look like five",
          "The HMM gets 71.0% of one-bond positions right. At six bonds it gets 33.8% right\n"
          "and predicts five more than half the time. Many errors are off by a single bond.")
    title(171,"Predicted count for each true count")
    mx=read("confusion_counts").set_index("actual").to_numpy()
    rel=mx/mx.sum(axis=1)[:,None]
    ax=axis(104,218,351,244)
    cmap=LinearSegmentedColormap.from_list("counts",["#f3f7f7","#aedbd4","#228f87","#075163"])
    ax.imshow(rel,aspect="auto",vmin=0,vmax=.75,cmap=cmap)
    ax.set_xticks(np.arange(6),range(1,7))
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(6),range(1,7))
    ax.set_ylabel("True bond count",labelpad=14,fontsize=10,weight="bold")
    ax.set_xticks(np.arange(.5,5),minor=True)
    ax.set_yticks(np.arange(.5,5),minor=True)
    ax.tick_params(which="minor",length=0)
    ax.grid(which="minor",color="white",lw=1.6)
    for (i,j),v in np.ndenumerate(rel):
        label=f"{v:.1%}" if v>=.001 else ("<0.1%" if v>0 else "–")
        ax.text(j,i,label,ha="center",va="center",color="white" if v>.44 else INK,
                weight="bold" if i==j else "normal",fontsize=9.4)
    text(562,202,"Positions",9,SLATE,True,"right")
    for j,v in enumerate(mx.sum(axis=1)):text(562,233+40.67*j,f"{v:,}",10,INK,False,"right")
    note(483,"Rows sum to 100% before rounding. The diagonal shows exact calls. A dash indicates zero observations.\n"
             "Each of the 1,109,999 labeled positions contributes once.")
    crop("confusion",159,524)
    title(544,"Counts around changes")
    text(40,573,"Accuracy was 58.8% at the center of steady five-frame windows and 45.2% if the\n"
                "count changed within the window. This comparison excludes gaps and track edges.\n"
                "Only 15.2% of true changes had a matching call within two seconds.")
    title(650,"What confidence means")
    text(40,677,"The mean probability assigned to the chosen count was 57.8%, 1.7 points above\n"
                "measured accuracy. This gap shows mild overconfidence. The true limit is unknown.")
    finish(pdf)


def sites(pdf):
    begin(4,"SITE CLASSIFICATION","Choosing six or 18 sites",
          "The model fits both possibilities using up to 250 tracks per movie. It favors the site\n"
          "count that gives the observed positions higher likelihood. This is a movie-level choice.")
    title(173,"35 of 36 movies with known site counts classified correctly")
    text(40,206,"All 26 six-site movies and nine of ten 18-site movies were identified correctly.\n"
                "The one error was an 18-site movie classified as six. The catalog supplies the\n"
                "site count for every main-set movie, including the missed case.")
    title(284,"Exact bond counts in six simulated movies")
    d=read("site_simulations")
    ax=axis(68,335,475,146)
    ax.set(ylim=(0,.57),xlim=(-.65,1.65),xticks=[0,1],xticklabels=["Two six-site movies","Four 18-site movies"],
           yticks=[0,.2,.4],yticklabels=["0%","20%","40%"])
    ax.grid(axis="y",color=LINE)
    for col,field,label,offset in [(TEAL,"six","Six-site model",-.181),(RUST,"eighteen","18-site model",.181)]:
        a=np.arange(2)+offset
        ax.bar(a,d[field],.33,color=col,label=label)
        for i,v in zip(a,d[field]):ax.text(i,v+.014,f"{v:.1%}",ha="center",weight="bold")
    ax.legend(loc="lower center",bbox_to_anchor=(.5,.99),frameon=False,ncol=2,fontsize=9)
    note(519,"Each bar averages the exact-count percentages of the simulated movies in its group. Results describe\n"
             "these simulations only. No real 18-site movie has per-position ground truth.")
    crop("sites",270,560)
    title(580,"Why we reviewed the fallback")
    text(40,609,"The original rule required perfect validation and assigned six sites to every test\n"
                "movie. The reviewed rule considers the direction of the errors. It accepts the\n"
                "classifier when it beats an all-six rule, avoids false 18-site calls on known movies\n"
                "and passes the simulation and convergence checks.")
    note(697,"This rule was chosen after seeing validation results. With only 26 known six-site comparisons, zero\n"
             "observed false positives leaves uncertainty about future errors.")
    finish(pdf)


def rates(pdf):
    begin(5,"KINETICS","How close were the estimates?",
          "We withheld each known movie’s answers in turn and recalibrated on the other two.\n"
          "We tested the pooled split used for 137 movies. Three separate examples have labels.")
    title(174,"Errors on the three examples")
    scores=read("kinetic_validation").set_index("parameter")
    text(40,211,"Parameter",9,SLATE,True)
    for x,label in [(259,"Log error"),(395,"Mean % error"),(570,"Signed % range")]:
        text(x,211,label,9,SLATE,True,"right")
    rule(230)
    labels=[("D_anchor","Diffusion"),("kon","Formation"),("koff","Release"),("kdig","Digestion")]
    for i,(key,label) in enumerate(labels):
        y=241+32*i
        row=scores.loc[key]
        text(40,y,label,10.5,INK,True)
        text(259,y,f"{row.mean_abs_log10_err:.4f}",10.5,INK,False,"right")
        text(395,y,f"{row.mean_abs_relative_err:.1%}"+(" *" if row.positive_truths < row.movies else ""),
             10.5,TEAL,True,"right")
        interval=f"{row.min_relative_err:+.1%} to {row.max_relative_err:+.1%}".replace("-","−")
        text(570,y,interval,10.5,INK,False,"right")
        rule(y+21)
    note(372,"Both means use absolute errors. The organizer’s log score uses base 10 and includes all three movies.\n"
             "* Percentages for digestion use only the two positive cases. The true zero is shown below.")
    title(431,"Why a small total error can hide a large rate error")
    text(40,459,"Release and digestion each remove one bond. Total loss had 5.6% mean absolute\n"
                "percentage error. In one movie the total was only 1.4% low, yet the release rate\n"
                "was 55.7% low. We assigned 0.00207 per second to digestion when it was zero.")
    title(541,"The formation adjustment overshot")
    text(40,570,"We used changes in particle arrivals to estimate the formation rate at the start.\n"
                "On these examples, the adjustment raised mean absolute percentage error from\n"
                "4.6% to 18.6%. The largest overestimate was 39.0% in the zero-digestion movie.")
    title(648,"What this check covers")
    note(677,"We reused the six-site motion fits. These movies helped shape the method, so this is a diagnostic.\n"
             "We cannot verify the individual splits for 13 other movies or score the hidden challenge data.")
    finish(pdf)


def delivery(pdf):
    d=read("conditions").set_index("group")
    t=d.loc["Test"]
    a=d.drop(index="Test")
    begin(6,"RESULTS","What the estimates support",
          "We estimated formation, release, digestion and single-anchor diffusion for each\n"
          "movie. The hardest distinction is whether a lost bond was released or digested.")
    title(170,"Mean confidence by experimental condition")
    ax=axis(75,213,495,137)
    bars=np.arange(len(a))
    ax.set(xlim=(-.6,len(a)-.4),ylim=(0,1),xticks=bars,xticklabels=a.index,yticks=[0,.25,.5,.75,1],
           yticklabels=["0%","25%","50%","75%","100%"])
    ax.tick_params(axis="x",labelsize=8)
    ax.bar(bars,a.model_confidence,color=[RUST if n else TEAL for n in a.eighteen_sites],width=.7)
    ax.grid(axis="y",color=LINE)
    for j,v in enumerate(a.model_confidence):
        ax.text(j,v+.026,f"{100*v:.0f}",ha="center",fontsize=8)
    note(388,"Bars show average model probability for the selected count, weighted by positions. Orange marks\n"
             "18-site conditions. True accuracy remains unknown. Each condition includes five movies.")
    crop("conditions",159,428)
    title(446,"The main uncertainty in the rate estimates")
    text(40,475,"The motion constrains total loss more directly than its two components. Of 20\n"
                "movies with depletion profiles, three give narrower ranges and ten give partial\n"
                "information. Seven have broad ranges. Another 130 have no fitted profile.")
    text(40,544,"In 137 movies we use the same estimated digestion fraction of 55.0%. For each\n"
                "movie the total loss rate stays specific to that movie. This assumption can miss\n"
                "cases where the true digestion rate is zero.")
    title(621,"Overnight baseline · site review in progress")
    text(40,648,f"Main set   ·   75 movies, 65 with six sites and 10 with 18 sites.\n"
                f"Test set    ·   75 movies, {int(t.six_sites)} assigned six sites and {int(t.eighteen_sites)} assigned 18 sites.\n"
                f"Total          ·   {d.positions.sum():,} positions, 150 count files and two parameter tables.")
    note(714,"All 152 files passed the structural checks. The test assignments shown here predate the site review.")
    finish(pdf)


def main():
    OUT.mkdir(exist_ok=True)
    (ROOT/"reports").mkdir(exist_ok=True)
    with PdfPages(ROOT/"reports"/"tracking.pdf",metadata={"Title":"Counting bonds from motion"}) as pdf:
        for render in (first,model,errors,sites,rates,delivery):
            render(pdf)


if __name__=="__main__":
    main()
