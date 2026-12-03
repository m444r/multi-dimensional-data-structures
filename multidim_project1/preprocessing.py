
import pandas as pd
from pathlib import Path

#φορτωση αρχείου

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"

input_file = DATA_DIR / "Reviews.csv"
output_file = DATA_DIR / "Reviews_Clean.csv"

df = pd.read_csv(input_file, low_memory=False)

print("Initial dataset information:")
print("Number of reviews:", len(df))
print("Number of columns:", len(df.columns))
print("\nColumns:")
print(df.columns.tolist())


# 2. CHECK REQUIRED COLUMNS

required_columns = [
    "Id",
    "Score",
    "Time",
    "HelpfulnessNumerator",
    "HelpfulnessDenominator"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")


# 3. CLEAN TEXT FORMATTING

text_columns = ["ProductId", "UserId", "ProfileName",
                "Summary", "Text"]

for col in text_columns:
    if col in df.columns:
        df[col] = (
            df[col]
            .astype("string")
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )

        df[col] = df[col].replace("", pd.NA)


# 4. CHECK AND REMOVE EXACT DUPLICATES

initial_rows = len(df)

exact_duplicates = df.duplicated().sum()

print("\nExact duplicate records:", exact_duplicates)

df = df.drop_duplicates().copy()

print("Rows after removing exact duplicates:", len(df))


# 5. CONVERT NUMERIC COLUMNS

numeric_columns = [
    "Id",
    "Score",
    "Time",
    "HelpfulnessNumerator",
    "HelpfulnessDenominator"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")


# 6. CHECK DUPLICATE IDS

# Id must be an integer.
valid_id = (
    df["Id"].notna()
    & (df["Id"] % 1 == 0)
)

# Identify IDs appearing more than once.
duplicate_id_mask = (
    valid_id
    & df["Id"].duplicated(keep=False)
)

duplicate_id_records = df[duplicate_id_mask].copy()

print("\nRecords with duplicated Id:", len(duplicate_id_records))

# Save conflicting IDs for inspection.
duplicate_id_records.to_csv(
    REPORTS_DIR / "Duplicate_ID_Records.csv",
    index=False
)

# Remove all records with a duplicated Id.
df = df[~duplicate_id_mask].copy()


# 7. CHECK MISSING VALUES

print("\nMissing values before removing invalid records:")
print(df.isnull().sum())

# Columns required for the numerical indexing phase.
essential_columns = [
    "Id",
    "Score",
    "Time",
    "HelpfulnessNumerator",
    "HelpfulnessDenominator"
]

# Identify records missing essential information.
missing_essential = df[essential_columns].isnull().any(axis=1)

missing_records = df[missing_essential].copy()

print("\nRecords with missing essential values:",
      len(missing_records))

# Remove records missing essential information.
df = df[~missing_essential].copy()


# 8. CHECK DATA VALIDITY

# Score must be between 1 and 5.
invalid_score = ~df["Score"].between(1, 5)

# Helpfulness values cannot be negative.
invalid_helpfulness = (
    (df["HelpfulnessNumerator"] < 0)
    | (df["HelpfulnessDenominator"] < 0)
)

# Numerator cannot exceed denominator.
invalid_votes = (
    df["HelpfulnessNumerator"]
    > df["HelpfulnessDenominator"]
)

# Unix timestamp must be convertible to datetime.
df["ReviewDate"] = pd.to_datetime(
    df["Time"],
    unit="s",
    utc=True,
    errors="coerce"
)

invalid_time = df["ReviewDate"].isna()

invalid_records_mask = (
    invalid_score
    | invalid_helpfulness
    | invalid_votes
    | invalid_time
)

invalid_records = df[invalid_records_mask].copy()

print("\nInvalid records:", len(invalid_records))

invalid_records.to_csv(
    REPORTS_DIR / "Invalid_Records.csv",
    index=False
)

# Remove invalid records.
df = df[~invalid_records_mask].copy()


# 9. FORMAT DATA TYPES

df["Id"] = df["Id"].astype("int64")

df["Score"] = df["Score"].astype("int64")

df["HelpfulnessNumerator"] = (
    df["HelpfulnessNumerator"].astype("int64")
)

df["HelpfulnessDenominator"] = (
    df["HelpfulnessDenominator"].astype("int64")
)

# Keep the original Unix timestamp as an integer.
df["Time"] = df["Time"].astype("int64")


# 10. FINAL CHECKS

print("\nFINAL DATASET INFORMATION")
print("-------------------------")

print("Remaining reviews:", len(df))

print("Unique IDs:", df["Id"].nunique())

print("Duplicate IDs:", df["Id"].duplicated().sum())

print("\nMissing values:")
print(df.isnull().sum())

print("\nData types:")
print(df.dtypes)


# 11. SAVE CLEAN DATASET

df.to_csv(output_file, index=False)

print("\nClean dataset saved successfully!")
