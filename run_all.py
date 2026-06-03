from pathlib import Path
import runpy
import sys


PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

SCRIPTS = [
    PROJECT_ROOT / "scripts" / "01_data_preprocessing.py",
    PROJECT_ROOT / "scripts" / "02_eda_plots.py",
    PROJECT_ROOT / "scripts" / "03_train_models.py",
    PROJECT_ROOT / "scripts" / "04_compare_models.py",
]


def main():
    for script in SCRIPTS:
        print(f"\n\n### Running {script.name} ###")
        runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
