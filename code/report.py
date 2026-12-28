"""Rebuild policy estimates and article from the checked-in balanced panel."""
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS
from scipy.stats import chi2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
tables = root / "output/tables"
docs = root / "docs"
panel = pd.read_csv(root / "data/processed/panel.csv")
laws = pd.read_csv(root / "data/raw/law_dates.csv", parse_dates=["primary_ban_date"]).set_index("state_abbrev")
rates = panel.pivot(index="state_abbrev", columns="year", values="fatalities_per_100m_vmt")
assert rates.shape == (51, 13) and not rates.isna().any().any()
dates = laws.loc[rates.index, "primary_ban_date"]
start = dates.dt.year.fillna(9999).astype(int)
years = rates.columns.to_numpy()
start = start.where(start <= years[-1], 9999)
keep = start > years[0]
y = rates[keep].to_numpy()
g = start[keep].to_numpy()
treated = years >= g[:, None]
index = pd.MultiIndex.from_product([rates.index[keep], years])
outcome = pd.Series(y.ravel(), index=index)

def fit(columns):
    x = pd.DataFrame(columns, index=index, dtype=float)
    return PanelOLS(outcome, x, entity_effects=True, time_effects=True).fit(
        cov_type="clustered", cluster_entity=True)

twfe = fit({"treated": treated.ravel()})
twfe.params.to_frame("estimate").assign(se=twfe.std_errors).to_csv(tables/"twfe_results.csv")
relative = np.clip(years - g[:, None], -5, 5)
event = fit({str(k): ((relative == k) & (g[:, None] < 9999)).ravel()
             for k in range(-5, 6) if k != -1})
leads = event.params.values[:4]
wald = leads @ np.linalg.solve(event.cov.values[:4, :4], leads)
p = chi2.sf(wald, 4)
event.params.to_frame("estimate").assign(se=event.std_errors).to_csv(tables/"event_study_coefficients.csv")

# Each informative pair of states and pair of years contributes one unit
# of treatment variation. Collapse these contrasts by cohort and direction.
parts = []
for early, late in combinations(np.unique(g), 2):
    gap = y[g == early].mean(0) - y[g == late].mean(0)
    middle = (years >= early) & (years < late)
    for label, outside in [("Never treated" if late==9999 else "Earlier vs later", years < early),
                           ("Later vs earlier", years >= late)]:
        if outside.any():
            count = sum(g==early)*sum(g==late)*sum(middle)*sum(outside)
            parts.append([early, late, label, gap[middle].mean()-gap[outside].mean(), count])
bacon = pd.DataFrame(parts, columns=["early","late","comparison","effect","pairs"])
bacon["weight"] = bacon.pairs / bacon.pairs.sum()
assert np.isclose(bacon.weight @ bacon.effect, twfe.params.iloc[0])
bacon.to_csv(tables/"bacon_decomposition.csv", index=False)
weights = bacon.groupby("comparison").weight.sum()
weights.to_csv(tables/"bacon_summary.csv")

def estimate(adoption, omit_transition=False):
    # Pool state-year effects with a common never-treated comparison group.
    # Each state's influence includes all its years, including reused controls.
    controls = g == 9999
    cells = []
    for i in np.where(~controls)[0]:
        a = adoption[i]
        base = g[i]-1 if omit_transition else a-1
        for t in years:
            if omit_transition and g[i] <= t < a:
                continue
            delta = y[:, t-years[0]] - y[:, base-years[0]]
            centered = delta - delta[controls].mean()
            cells.append((i, t-a, centered))
    def pool(rows):
        att = np.mean([d[i] for i,k,d in rows])
        influence = np.zeros(len(g))
        for i,k,d in rows:
            influence[i] += d[i]-att
            influence[controls] -= d[controls]/controls.sum()
        return att, influence/len(rows)
    overall = pool([row for row in cells if row[1]>=0])
    return overall, cells, pool

(att, influence), cells, pool = estimate(g)
full = g + ((dates[keep].dt.dayofyear.fillna(1).to_numpy()>1) & (g<9999))
(full_att, full_if), _, _ = estimate(full, True)
se = np.linalg.norm(influence)
events = []
vectors = []
for k in range(-5,6):
    rows = [row for row in cells if row[1]==k]
    effect, vec = pool(rows)
    events.append([k, effect, np.linalg.norm(vec), len(rows)])
    vectors.append(vec)
dyn = pd.DataFrame(events, columns=["year","effect","se","states"])
scaled = np.array(vectors)[dyn.se>0] / dyn.se[dyn.se>0].to_numpy()[:,None]
draws = np.random.default_rng(42).standard_normal((9999,len(g))) @ scaled.T
critical = np.quantile(np.abs(draws).max(axis=1), .95)
dyn["band"] = critical*dyn.se
dyn.to_csv(tables/"cs_aggregations.csv",index=False)
pd.DataFrame([[a,k,np.mean([d[i] for i,e,d in cells if g[i]==a and e==k])]
              for a,k in sorted({(g[i],k) for i,k,d in cells})],
             columns=["cohort","event_time","effect"]).to_csv(tables/"cs_att_gt.csv",index=False)
fig,ax = plt.subplots(figsize=(8,4))
ax.axhline(0,color="#607580",lw=1)
ax.axvline(-.5,color="#88999a",ls=":")
ax.errorbar(dyn.year,dyn.effect,yerr=dyn.band,fmt="o",capsize=4,color="#00756b")
ax.set(xticks=dyn.year,xlabel="Years from adoption",ylabel="Deaths per 100 million miles")
ax.spines[["top","right"]].set_visible(False)
fig.tight_layout()
fig.savefig(docs/"effects.png",dpi=160)
grid = """.. .. .. .. .. .. .. .. .. .. .. ME
WA ID MT ND MN WI .. .. .. VT NH ..
OR NV WY SD IA IL IN MI NY MA .. ..
CA UT CO NE MO KY OH PA NJ CT RI ..
.. AZ NM KS AR TN WV VA MD DE .. ..
.. .. OK LA MS AL GA NC DC .. .. ..
AK HI TX .. .. .. .. SC .. .. .. ..
.. .. .. .. .. .. .. FL .. .. .. .."""
fig,ax = plt.subplots(figsize=(9,5))
assert set(grid.split())-{".."} == set(start.index)
for j,row in enumerate(grid.splitlines()):
    for i,state in enumerate(row.split()):
        if state=="..":
            continue
        a=start[state]
        color="#dce5ea" if a==9999 else "#efc28c" if a<=2010 else "#99d9c7"
        ax.add_patch(plt.Rectangle((i,-j),.97,.97,color=color))
        ax.text(i+.48,.48-j,state+("\n"+str(a) if a!=9999 else ""),ha="center",va="center",fontsize=10)
ax.set(xlim=(0,12),ylim=(-7,1))
ax.axis("off")
fig.savefig(docs/"adoption.png",bbox_inches="tight",dpi=160)
def interval(value,error):
    return f"{value:+.3f} ({value-1.96*error:+.3f} to {value+1.96*error:+.3f})"
html = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Do handheld device bans save lives?</title><link rel="stylesheet" href="article.css"><main>
<nav><a href="https://www.grantbradywilliams.com/projects">← Grant Williams · Portfolio</a><a href="https://github.com/grantbw4/texting-ban-did">View code ↗</a></nav>
<h1>Do handheld device bans save lives?</h1><div class="meta">Grant Brady Williams · Updated December 28, 2026</div>
<p class="lead">I estimated a change of {att:+.3f} deaths per 100 million miles driven. The 95% interval runs from {att-1.96*se:+.3f} to {att+1.96*se:+.3f}. These data leave room for both a reduction and an increase.</p>
<p>Reading <i>Freakonomics</i> got me interested in what happens when states change their laws at different times. I wanted to try the idea on a question that comes up every time I see someone texting behind the wheel.</p>
<p>A primary enforcement law lets an officer pull someone over solely for using a handheld device. I compared changes in deaths per mile in the {sum(g<9999)} states that adopted one with changes in the {sum(g==9999)} states without one during 2010–2022.</p>
<h2>When did the laws take effect?</h2><figure><img src="adoption.png" alt="State tiles showing the year each primary ban took effect"><figcaption>Green marks new adopters. Gray marks controls. Orange marks five jurisdictions already treated at baseline, excluded from estimation. <a href="https://github.com/grantbw4/texting-ban-did/blob/main/data/raw/law_dates.csv">Dates by state</a></figcaption></figure>
<h2>What changed after adoption?</h2><figure><img src="effects.png" alt="Estimated changes with simultaneous intervals relative to the year before adoption"><figcaption>Each dot compares adopting states with controls relative to year −1. Bars are simultaneous 95% bands. At +5 years, {dyn.states.iloc[-1]} adopting states still contribute.</figcaption></figure>
<p>A law that starts in October gets just three months to affect that year’s numbers. Dropping partial years and starting with the first full calendar year gives {interval(full_att,np.linalg.norm(full_if))}, with the 95% interval in parentheses.</p>
<p>These are all traffic deaths. Even a substantial change in phone-related crashes could be hard to see in the overall rate. Changes in enforcement, other safety laws and pandemic-era driving patterns could also move the two groups differently.</p>
<details><summary>Estimation, uncertainty and data sources</summary>
<p>I used NHTSA FARS deaths, FHWA VM-2 mileage and a hand-coded IIHS/GHSA law calendar. The full panel has {rates.size} observations. The estimation sample has {y.size}.</p>
<p>Following <a href="https://bcallaway11.github.io/did/">Callaway and Sant’Anna</a>, I compare each adoption cohort to never-treated controls using the year before adoption as baseline. Each observed treated state-year has equal weight. I aggregate influence contributions within state, including shared controls. The chart uses 9,999 Gaussian multiplier draws. Small cohorts limit precision.</p>
<p>The two-way fixed effects estimate is {interval(twfe.params.iloc[0],twfe.std_errors.iloc[0])}. Later versus earlier comparisons account for {weights['Later vs earlier']:.1%} of the decomposition. A joint test of four pre-treatment leads using the full state-clustered covariance gives χ² = {wald:.2f}, p = {p:.3f}. Pre-trends could still differ.</p>
<div class="scroll">{dyn.round(3).to_html(index=False,border=0)}</div></details>
<small>Revision · I removed always-treated jurisdictions, corrected comparison weights and accounted for dependence across years. This replaces the earlier uncertainty estimates.</small></main></html>"""
(docs/"index.html").write_text(html)
print(att,se,full_att,p,weights)
