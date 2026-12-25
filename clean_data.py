"""Clean raw POS transactions into the processed sales dataset.

The cleaning logic lives in :func:`clean_sales` so it can be unit-tested
with small synthetic frames, without needing the private raw workbook.
"""

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ["Quantity Sold", "Unit Price (₹)", "Revenue (₹)"]

# Revenue is money, so allow up to one paisa of rounding difference
# instead of demanding exact float equality.
REVENUE_TOLERANCE = 0.01


def clean_sales(df: pd.DataFrame) -> pd.DataFrame:
    """Return only real sales, after checking revenue consistency.

    Drops zero/negative-quantity transactions (they carry no demand
    signal) and raises ``ValueError`` if a required column is missing
    or if ``Revenue (₹)`` disagrees with ``Unit Price (₹) * Quantity
    Sold`` by more than :data:`REVENUE_TOLERANCE` on any kept row.
    The input frame is not modified.
    """
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    cleaned = df[df["Quantity Sold"] > 0].copy()

    expected_revenue = cleaned["Unit Price (₹)"] * cleaned["Quantity Sold"]
    mismatches = (cleaned["Revenue (₹)"] - expected_revenue).abs() > REVENUE_TOLERANCE
    if mismatches.any():
        raise ValueError(
            f"Revenue mismatch on {int(mismatches.sum())} record(s): "
            "Revenue (₹) != Unit Price (₹) * Quantity Sold"
        )

    return cleaned


def main() -> None:
    df = pd.read_excel(
        "data/raw/sales_data.xlsx",
        sheet_name="POS Transactions",
    )
    print("Original records:", len(df))

    df_cleaned = clean_sales(df)

    output_path = Path("data/processed/cleaned_sales.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_cleaned.to_csv(output_path, index=False)

    print("Cleaned records:", len(df_cleaned))
    print("Removed records:", len(df) - len(df_cleaned))
    print("Data cleaning completed!")


if __name__ == "__main__":
    main()
