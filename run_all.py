import subprocess
import sys

SCRIPTS = [
    "01_generate_corpus.py",
    "02_extract_features.py",
    "03_generate_design.py",
    "04_run_experiments.py",
    "05_analyze.py",
]

for script in SCRIPTS:
    print(f"\n================ Running {script} ================")
    subprocess.run([sys.executable, script], check=True)

print("\nPipeline complete! Check results/ for tables and plots.")