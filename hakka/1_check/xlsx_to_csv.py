import pandas as pd
from pathlib import Path

# 1. Setup your paths
source_dir = Path("../data/expert_real_xlsx")
target_dir = Path("../data/expert_real_csv")

# 2. Create the target directory if it doesn't exist
target_dir.mkdir(parents=True, exist_ok=True)

# 3. Loop through all .xlsx files in the source directory
for excel_file in source_dir.glob("*.xlsx"):
    try:
        # Read the Excel file
        # Note: This reads the first sheet by default
        df = pd.read_excel(excel_file)
        
        # Construct the new filename (change extension to .csv)
        csv_filename = excel_file.stem + ".csv"
        save_path = target_dir / csv_filename
        
        # Save as CSV
        # index=False prevents pandas from adding a new column for row numbers
        df.to_csv(save_path, index=False)
        
        print(f"Converted: {excel_file.name} -> {csv_filename}")
        
    except Exception as e:
        print(f"Failed to convert {excel_file.name}: {e}")

print("\nBatch conversion complete!")