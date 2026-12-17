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
    if name == "hmm":
        return pd.read_csv(ROOT/"experiments"/"results"/"comparison.csv")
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
    text(572,28,"17 DEC 2026   /   FINAL",8.8,SLATE,True,"right")
    rule(50)
    text(40,67,heading,22,INK,True,serif=True)
    text(40,110,intro,10.9)
    rule(745)
    text(40,757,"NISHANTA BARAL  AND  BRENDA ALVAREZ",8,SLATE,True)
    text(572,757,f"{n:02d}    /    07",8,TEAL,True,"right")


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
    title(656,"What we learned about the phage")
    text(40,684,"More LPS makes bonds form faster without changing how fast they are lost. Conditions\n"
                "with the same listed settings also split into two kinetic groups. See the next page.")
    finish(pdf)


def spread(ax,row,x,key,color,marker,vertical=True):
    """Median of five movies with a line from the smallest to the largest."""
    mid,low,high=(row[f"{key}_{stat}"] for stat in ("median","min","max"))
    ax.plot([x,x] if vertical else [low,high],[low,high] if vertical else [x,x],color=color,lw=1.3,alpha=.55,solid_capstyle="round")
    if vertical: ax.plot(x,mid,marker,color=color,ms=6.5,mec="white",mew=.8,zorder=4)


def findings(pdf):
    d=read("condition_kinetics").set_index("condition")
    f=read("kinetic_findings").set_index("finding")
    slope,steady=(f.loc[f"LPS exponent of {k}"] for k in ("starting kon","kon assuming steady LPS"))
    begin(2,"FINDINGS","What we learned about the phage",
          "Each movie was fitted on its own. Comparing the fits across conditions shows what\n"
          "controls how firmly a phage is held.")
    text(40,166,"More LPS speeds up bond formation",11,bold=True)
    text(328,166,"Same listed settings, two groups",11,bold=True)
    ax=axis(78,200,206,170)
    for name,shift in [("C15",1),("C09",.86),("C13",1.16),("C08",1)]:
        x=d.rel_lps[name]*shift
        spread(ax,d.loc[name],x*.95,"kon",TEAL,"o")
        spread(ax,d.loc[name],x*1.05,"loss",RUST,"s")
    u=np.array([.13,7.8])
    ax.plot(u,f.loc["starting kon at reference LPS, from the fit","value"]*u**slope.value,color=TEAL,lw=1,alpha=.6,zorder=0)
    ax.set(xscale="log",yscale="log",xlim=(.11,10),ylim=(.0017,.26),xticks=[.167,1,6],xticklabels=["0.167","1","6"],
           yticks=[.003,.01,.03,.1],yticklabels=["0.003","0.01","0.03","0.1"])
    ax.minorticks_off()
    ax.grid(axis="y",color=LINE)
    ax.set_xlabel("Relative LPS concentration",fontsize=9)
    ax.set_ylabel("Rate per second",fontsize=9)
    ax.text(1.9,.085,"Formation",ha="right",color=INK,weight="bold",fontsize=9)
    ax.text(2.5,.0088,"Total loss",ha="center",color=INK,weight="bold",fontsize=9)
    ax=axis(366,200,202,170)
    for names,color,marker in [(["C05","C09","C10","C11"],TEAL,"o"),(["C04","C12"],RUST,"s")]:
        for name in names:
            spread(ax,d.loc[name],d.loss_median[name],"kon",color,marker)
            spread(ax,d.loc[name],d.kon_median[name],"loss",color,marker,False)
    ax.set(xscale="log",yscale="log",xlim=(.0015,.03),ylim=(.0021,.05),xticks=[.002,.005,.01,.02],
           xticklabels=["0.002","0.005","0.01","0.02"],yticks=[.003,.01,.03],yticklabels=["0.003","0.01","0.03"])
    ax.minorticks_off()
    ax.grid(axis="y",color=LINE)
    ax.set_xlabel("Total loss per second",fontsize=9)
    ax.set_ylabel("Formation per second",fontsize=9)
    ax.text(.0112,.0225,"C05, C09\nC10, C11",ha="right",va="center",color=INK,fontsize=9)
    ax.text(.0046,.0047,"C04, C12",ha="left",va="center",color=INK,fontsize=9)
    note(414,"Left: 9NA with six sites in C15, C09, C13 and C08. Right: conditions that share 9NA, six sites and the\n"
             "reference concentrations. Markers are medians of five movies and lines run from smallest to largest.")
    crop("kinetics",153,452)
    title(466,"Bond formation follows LPS")
    text(40,491,f"Over a 36-fold range of LPS, formation rises with an exponent of {slope.value:.2f} ± {slope.standard_error:.2f}, close to\n"
                f"proportional. Median loss stays between {d.loss_median[['C15','C09','C13','C08']].min():.3f} and {d.loss_median[['C15','C09','C13','C08']].max():.3f} per second. Without the correction\n"
                f"for LPS used up during a movie, the exponent is {steady.value:.2f} ± {steady.standard_error:.2f}.")
    title(556,"Two groups share the same listed settings")
    text(40,581,f"C04 and C12 lose bonds {f.loc['ratio of median total loss','value']:.1f} times more slowly than C05, C09, C10 and C11, and form\n"
                f"them {f.loc['ratio of median kon','value']:.1f} times more slowly. The loss rates do not overlap in any of the 30 movies.\n"
                "Something that is not listed must differ.")
    title(646,"Digestion shows when LPS runs down")
    fall=-100*d.landing_change[["C02","C08","C13"]]
    n=int(d.digestion_above_zero[["C02","C08","C13"]].sum())
    text(40,671,f"New landings fell {fall.min():.0f}% to {fall.max():.0f}% in C02, C08 and C13, and did not change in C15, where LPS\n"
                f"is scarce. Digestion is above zero in all {n} movies of those three conditions, with a\n"
                f"median {100*f.loc['median digestion share, C02 C08 C13','value']:.0f}% share of bond loss.")
    finish(pdf)


def model(pdf):
    begin(3,"MODEL","How the model reads a track",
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
    labels=["Step patterns plus time (Doob)","HMM with shared speed","HMM with individual speeds"]
    vals=[scores.loc[k,"exact_accuracy"] for k in ("Doob (Phase 0)","HMM, refit, no particle spread","HMM, refit")]
    ax=axis(207,535,352,114)
    ax.set(xlim=(0,.69),xticks=[],yticks=range(3),yticklabels=labels,ylim=(2.5,-.5))
    ax.barh(range(3),vals,color=[SLATE,SLATE,TEAL],height=.5)
    for j,v in enumerate(vals):ax.text(v+.012,j,f"{v:.1%}",va="center",weight="bold")
    note(670,"Pooled exact accuracy across three held-out rotations. Speeds vary by about 13.5% between particles,\n"
             "close to the 16% drop in mobility from five bonds to six.")
    crop("models",488,717)
    finish(pdf)


def errors(pdf):
    begin(4,"VALIDATION","Six bonds often look like five",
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
    begin(5,"SITE CLASSIFICATION","Choosing six or 18 sites",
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
    title(580,"What it decided for the test movies")
    text(40,609,"Both fits converged on all 75 test movies. The comparison chose six sites for 63 and\n"
                "18 sites for 12. Three of the 12 were close calls. For those, the two models still give\n"
                "the same count at 67% to 89% of positions.")
    note(682,"We chose the rule for accepting this classifier after seeing the validation results. No known six-site\n"
             "movie was called 18, but 26 movies cannot rule out such errors. The true site counts are hidden.")
    finish(pdf)


def rates(pdf):
    begin(6,"RATE ACCURACY","How close were the estimates?",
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
    k=read("condition_kinetics").set_index("condition")
    t=d.loc["Test"]
    begin(7,"RESULTS","Estimates for every condition",
          "Medians over the movies in each condition. The four parameters were estimated for all\n"
          "150 movies. Formation is per free site and loss is per bond.")
    columns=[(40,"left"),(106,"left"),(172,"right"),(230,"right"),(278,"right"),(346,"right"),(398,"right"),(462,"right"),(516,"right"),(572,"right")]
    heads=["Condition","Phage","Sites","Phage","LPS","Formation","Loss","Diffusion","Mean","Confi-"]
    units=["","","","conc.","conc.","10⁻³ /s","10⁻³ /s","µm²/s","bonds","dence"]
    for (x,side),a,b in zip(columns,heads,units):
        text(x,160,a,8.6,SLATE,True,side)
        text(x,172,b,8.6,SLATE,False,side)
    rule(188)
    marks={"C05":" ᵃ","C10":" ᵇ","C11":" ᶜ"}
    for i,(name,row) in enumerate(d.iterrows()):
        y=194+15.2*i+(5 if name=="Test" else 0)
        if name=="Test":
            rule(y-4)
            first5=["Test","–","6 or 18","–","–"]
        else:
            q=k.loc[name]
            first5=[name+marks.get(name,""),q.particle,str(q.sites),f"{q.rel_particle:g}",f"{q.rel_lps:g}"]
        cells=first5+[f"{1000*row.median_kon:.1f}",f"{1000*row.median_loss:.1f}",f"{row.median_D_anchor:.2f}",f"{row.mean_count:.2f}",f"{row.model_confidence:.0%}"]
        for (x,side),v in zip(columns,cells):text(x,y,v,9.2,INK,x==40,side)
    note(449,"ᵃ High noise.   ᵇ 0.2 s per frame.   ᶜ 5 s per frame.   All others are 1 s with standard noise. Mean bonds and\n"
             "confidence are averaged over positions. Confidence is the model's own probability, not measured accuracy.")
    title(497,"The main uncertainty in the rate estimates")
    text(40,524,"Motion constrains total loss more directly than its two parts. Thirteen movies have\n"
                "enough LPS depletion for their own split between release and digestion. The other 137\n"
                "use a pooled digestion share of 55.0%, which can miss cases where digestion is zero.")
    title(606,"What the submission contains")
    text(40,633,f"Main set   ·   75 movies, 65 with six sites and 10 with 18 sites.\n"
                f"Test set    ·   75 movies, {int(t.six_sites)} assigned six sites and {int(t.eighteen_sites)} assigned 18 sites.\n"
                f"Total          ·   {d.positions.sum():,} positions, 150 count files and two parameter tables.")
    note(702,"All 152 files passed the structural checks. The answers for these movies are hidden.")
    finish(pdf)


def main():
    OUT.mkdir(exist_ok=True)
    (ROOT/"reports").mkdir(exist_ok=True)
    with PdfPages(ROOT/"reports"/"tracking.pdf",metadata={"Title":"Counting bonds from motion"}) as pdf:
        for render in (first,findings,model,errors,sites,rates,delivery):
            render(pdf)


if __name__=="__main__":
    main()
