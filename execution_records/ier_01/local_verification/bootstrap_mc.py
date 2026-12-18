import numpy as np, json
from routerinterp.representations.t011_r2.metrics import topic_clustered_bootstrap_median
rng=np.random.default_rng(0)
topics=[f"t{i}" for i in range(15) for _ in range(8)]                       # 15 topics x 8 records, as in the pilot
tl=rng.normal(0,0.02,15); vals=np.array([0.955+tl[int(t[1:])]+rng.normal(0,0.01) for t in topics])  # median near the 0.95 threshold
res={}
for B in (32,2000):
    lows=[];widths=[]
    for s in range(200):
        r=topic_clustered_bootstrap_median(vals,topics,seed=1000+s,n_bootstrap=B); lows.append(r["ci95_low"]); widths.append(r["ci95_width"])
    lows=np.array(lows)
    res[B]={"ci95_low_mean":round(float(lows.mean()),4),"ci95_low_sd_across_seeds":round(float(lows.std()),4),
            "frac_seeds_ci95_low_ge_0.95":round(float((lows>=0.95).mean()),3),"ci95_width_mean":round(float(np.mean(widths)),4)}
print(json.dumps(res,indent=1))
