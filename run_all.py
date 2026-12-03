"""Run the full pipeline in section order (≈ 30–40 min on 2 CPU cores; GPBoost dominates).

    python run_all.py              # everything
    python run_all.py --no-gpboost # skip GPBoost in Section 4.4 (≈ 10 min total)
"""
import runpy
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Works whether this file sits in the project root or inside code/
CODE = HERE / "code" if (HERE / "code" / "common.py").exists() else HERE
STEPS = [
    ("01_prepare_data.py", "Data preparation (N = 221,718; California 19,448)"),
    ("logo_runs.py", "Leave-one-group-out runs (cached)"),
    ("02_sec3_3_figure1_decomposition.py", "3.3  Figure 1"),
    ("03_sec3_5_figure2_gate.py", "3.5  Figure 2"),
    ("04_sec4_1_table1_validation_designs.py", "4.1  Table 1"),
    ("05_sec4_2_table2_failure_source.py", "4.2  Table 2"),
    ("06_sec4_4_table3_figure3_calibration.py", "4.4  Table 3 + Figure 3"),
    ("07_sec4_6_figure4_spatial.py", "4.6  Figure 4"),
    ("08_sec5_table4_deployment_decisions.py", "5    Table 4"),
]

if __name__ == "__main__":
    extra = [a for a in sys.argv[1:] if a == "--no-gpboost"]
    for script, label in STEPS:
        print(f"\n=== {label}  ({script})")
        args = [sys.executable, str(CODE / script)]
        if script.startswith("06_"):
            args += extra
        subprocess.run(args, cwd=CODE, check=True)
    print(f"\nDone. Outputs in {CODE.parent / 'output'}")
