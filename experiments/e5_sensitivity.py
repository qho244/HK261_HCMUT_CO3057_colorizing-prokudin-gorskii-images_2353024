"""E5 - Parameter sensitivity of the main method (ZNCC on gradient magnitude, pyramid).
One parameter is changed at a time; the plates are the default E1-style plates."""
from common import TABLES, summarise, write_csv
from synthetic_runner import run_conditions

DEFAULTS = dict(stop_size=500, margin=0.1, sigma_feat=1.5, fine_radius=2)
GRID = {
    "stop_size": [250, 500, 1000],
    "margin": [0.0, 0.05, 0.1, 0.2],
    "sigma_feat": [0.0, 0.75, 1.5, 3.0],
    "fine_radius": [1, 2, 3],
}


def run():
    # the synthetic config is fixed, so every condition is evaluated on exactly the same plates
    conds = [(p, v, {}, {p: v}) for p, vals in GRID.items() for v in vals]
    rows = run_conditions(5, conds, ["zncc-grad"])
    write_csv(TABLES / "e5_raw.csv", rows)
    summ = summarise(rows, ["variable", "value"])
    for d in summ:
        d["is_default"] = DEFAULTS[d["variable"]] == type(DEFAULTS[d["variable"]])(float(d["value"]))
    write_csv(TABLES / "e5_summary.csv", summ)


if __name__ == "__main__":
    run()
