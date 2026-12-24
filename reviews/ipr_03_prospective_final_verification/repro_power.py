import json, sys
from pathlib import Path
ROOT = Path(sys.argv[1]); sys.path.insert(0, str(ROOT / "src"))
from routerinterp.representations.ipr03_prospective.power import assess_evaluation_power
got = assess_evaluation_power(n_evaluation_topics=48, expansion_feasible=False, root=ROOT)
ref = json.loads((ROOT / "execution_records/ipr_03_prospective_prep/joint_power.json").read_text())
a = [(r["dose"], r["n_flips"], r["gate_power"]) for r in got["dose_scenarios"]]
b = [(r["dose"], r["n_flips"], r["gate_power"]) for r in ref["dose_scenarios"]]
print(json.dumps({"identical_scenarios": a == b,
                  "identical_joint": got["cross_dose_dependence"] == ref["cross_dose_dependence"]}))
