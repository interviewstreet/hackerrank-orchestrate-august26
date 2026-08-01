from pathlib import Path
import pandas as pd

dataset = Path("../dataset")

for csv_file in sorted(dataset.glob("*.csv")):
    columns = pd.read_csv(csv_file, nrows=0).columns.tolist()
    print(f"\n{csv_file.name}")
    print(columns)