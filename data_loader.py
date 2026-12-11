
from pathlib import Path
import re
import pandas as pd


DATA_DIR = Path(__file__).parent / "data" / "swiggy"


COLUMN_ALIASES = {
    "name": [
        "name", "restaurant", "restaurant_name",
        "restaurantname", "outlet_name"
    ],
    "city": [
        "city", "location_city", "town"
    ],
    "rating": [
        "rating", "restaurant_rating", "avg_rating"
    ],
    "rating_count": [
        "rating_count", "ratingcount", "votes",
        "number_of_ratings"
    ],
    "cost": [
        "cost", "cost_for_two", "price",
        "average_cost", "avg_cost"
    ],
    "cuisine": [
        "cuisine", "cuisines", "food_type",
        "category"
    ],
    "address": [
        "address", "restaurant_address",
        "location", "locality"
    ],
    "menu": [
        "menu", "menu_items", "items",
        "food_items"
    ],
    "link": [
        "link", "url", "restaurant_url"
    ]
}


def normalize_column(column):
    return re.sub(r"[^a-z0-9]", "", str(column).lower())


def read_csv_file(file_path):
    encodings = ["utf-8", "utf-8-sig", "latin1"]

    for encoding in encodings:
        try:
            return pd.read_csv(
                file_path,
                encoding=encoding,
                low_memory=False
            )
        except (UnicodeDecodeError, pd.errors.ParserError):
            continue

    return None


def detect_columns(df):
    normalized = {
        normalize_column(column): column
        for column in df.columns
    }

    detected = {}

    for field, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            normalized_alias = normalize_column(alias)

            if normalized_alias in normalized:
                detected[field] = normalized[normalized_alias]
                break

    return detected


def clean_price(value):
    if pd.isna(value):
        return None

    match = re.search(r"\d[\d,]*(?:\.\d+)?", str(value))

    if match:
        try:
            return float(match.group(0).replace(",", ""))
        except ValueError:
            return None

    return None


def clean_rating(value):
    if pd.isna(value):
        return None

    try:
        rating = float(str(value).strip())

        if 0 <= rating <= 5:
            return rating

    except (ValueError, TypeError):
        pass

    return None


def load_restaurants():
    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {DATA_DIR}"
        )

    csv_files = list(DATA_DIR.rglob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(
            "No CSV files found inside data/swiggy."
        )

    candidates = []

    for file_path in csv_files:
        df = read_csv_file(file_path)

        if df is None or df.empty:
            continue

        columns = detect_columns(df)

        # A restaurant name is required.
        if "name" not in columns:
            continue

        # Prefer files with the most restaurant-related fields.
        score = len(columns)

        candidates.append(
            (score, len(df), file_path, df, columns)
        )

    if not candidates:
        raise ValueError(
            "Could not identify a restaurant CSV. "
            "Please check the dataset columns."
        )

    # Select the most suitable restaurant file.
    candidates.sort(
        key=lambda item: (item[0], item[1]),
        reverse=True
    )

    _, _, selected_file, raw_df, columns = candidates[0]

    result = pd.DataFrame()

    for field, source_column in columns.items():
        result[field] = raw_df[source_column]

    # Normalize fields used by the app.
    for field in ["name", "city", "cuisine", "address", "menu", "link"]:
        if field not in result.columns:
            result[field] = ""

        result[field] = (
            result[field]
            .fillna("")
            .astype(str)
            .str.strip()
        )

    if "rating" not in result.columns:
        result["rating"] = None

    if "cost" not in result.columns:
        result["cost"] = None

    if "rating_count" not in result.columns:
        result["rating_count"] = ""

    result["rating"] = result["rating"].apply(clean_rating)
    result["cost"] = result["cost"].apply(clean_price)

    result["name"] = result["name"].str.strip()

    result = result[
        result["name"].ne("")
    ].copy()

    result = result.drop_duplicates(
        subset=["name", "city", "address"]
    )

    result.reset_index(drop=True, inplace=True)

    result["search_text"] = (
        result["name"].fillna("")
        + " "
        + result["city"].fillna("")
        + " "
        + result["cuisine"].fillna("")
        + " "
        + result["address"].fillna("")
    ).str.lower()

    metadata = {
        "source_file": str(selected_file),
        "source_rows": len(raw_df),
        "restaurant_count": len(result),
        "detected_columns": columns,
        "all_csv_files": [str(file) for file in csv_files]
    }

    return result, metadata


def search_restaurants(
    df,
    query="",
    city="All",
    cuisine="All",
    min_rating=0.0,
    max_cost=None,
    limit=10
):
    filtered = df.copy()

    if city != "All":
        filtered = filtered[
            filtered["city"].str.lower() == city.lower()
        ]

    if cuisine != "All":
        filtered = filtered[
            filtered["cuisine"].str.contains(
                re.escape(cuisine),
                case=False,
                na=False
            )
        ]

    if min_rating > 0:
        filtered = filtered[
            filtered["rating"].fillna(0) >= min_rating
        ]

    if max_cost is not None:
        filtered = filtered[
            filtered["cost"].notna()
            & (filtered["cost"] <= max_cost)
        ]

    if query.strip():
        words = query.lower().split()

        # Require all query terms to match somewhere in the
        # combined restaurant search text.
        mask = filtered["search_text"].apply(
            lambda value: all(word in value for word in words)
        )

        filtered = filtered[mask]

    filtered = filtered.sort_values(
        by="rating",
        ascending=False,
        na_position="last"
    )

    return filtered.head(limit)
