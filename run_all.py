
import subprocess
import sys
import os

# Project folder
project_folder = os.path.dirname(os.path.abspath(__file__))

# Scripts in correct execution order
scripts = [
    "clean_data.py",
    "encode_data.py",
    "outlier_detection.py",
    "feature_engineering.py",
    "scale_data.py",
    "visualization.py",
    "data_quality_report.py"
]

print("\n======================================")
print(" SMARTDATA - AUTOMATED PREPROCESSING")
print("======================================")

for script in scripts:

    print(f"\nRunning {script}...")
    print("-" * 40)

    result = subprocess.run(
        [sys.executable, os.path.join(project_folder, script)],
        cwd=project_folder
    )

    if result.returncode != 0:
        print(f"\nERROR: {script} failed!")
        print("Pipeline stopped.")
        sys.exit(result.returncode)

    print(f"{script} completed successfully!")

print("\n======================================")
print(" ALL TASKS COMPLETED SUCCESSFULLY!")
print("======================================")

print("\nCheck the data and outputs folders.")
