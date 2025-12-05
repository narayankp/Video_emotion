import pandas as pd
import os

# Input and output paths
input_path = "data/fer2013.csv"
output_train = "data/fer2013_happy_sad_train.csv"
output_val = "data/fer2013_happy_sad_val.csv"

# Load original FER2013 CSV
df = pd.read_csv(input_path)

# FER2013 label meanings:
# 0=Angry, 1=Disgust, 2=Fear, 3=Happy, 4=Sad, 5=Surprise, 6=Neutral

# Keep only Happy (3) and Sad (4)
df = df[df["emotion"].isin([3, 4])]

# Map them to binary labels: 0 -> happy, 1 -> sad
df["emotion"] = df["emotion"].map({3: 0, 4: 1})

# Split by 'Usage' column (Training / PublicTest / PrivateTest)
train_df = df[df["Usage"] == "Training"]
val_df = df[df["Usage"] != "Training"]

# Save to new CSVs
os.makedirs("data", exist_ok=True)
train_df.to_csv(output_train, index=False)
val_df.to_csv(output_val, index=False)

print(f"✅ Saved filtered datasets:")
print(f"  - Training: {output_train} ({len(train_df)} samples)")
print(f"  - Validation: {output_val} ({len(val_df)} samples)")
