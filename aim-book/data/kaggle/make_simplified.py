"""Build the simplified ("practice") versions of the Kaggle datasets used in the
Hands-On sections of the book.

Each chapter works on a small, clean extract of a public Kaggle dataset; the
exercises then send the reader back to the full original.  The extracts are
deterministic (fixed seeds), so anybody can rebuild them from the originals:

    pip install kagglehub
    python data/kaggle/make_simplified.py            # downloads with kagglehub
    python data/kaggle/make_simplified.py --raw DIR  # DIR/<owner>_<name>/... already downloaded

Only extracts of datasets whose licence allows redistribution are committed to
the repository (see data/kaggle/README.md); the others are rebuilt on the fly
by the notebooks.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
RAW = None


def fetch(ref: str) -> Path:
    """Folder holding the files of Kaggle dataset `ref` (owner/name)."""
    if RAW is not None:
        p = RAW / ref.replace("/", "_")
        if p.exists():
            return p
    import kagglehub
    return Path(kagglehub.dataset_download(ref))


def save(df: pd.DataFrame, name: str):
    path = OUT / name
    df.to_csv(path, index=False)
    print(f"{name:42s} {len(df):7d} rows  {path.stat().st_size / 1e6:5.2f} MB")


# ---------------------------------------------------------------- chapter 1
def ch01_netflix():
    df = pd.read_csv(fetch("shivamb/netflix-shows") / "netflix_titles.csv")
    out = pd.DataFrame({
        "title": df["title"],
        "type": df["type"],
        "country": df["country"].str.split(",").str[0].str.strip(),
        "release_year": df["release_year"],
        "rating": df["rating"],
        "minutes": df["duration"].where(df["type"] == "Movie").str.extract(r"(\d+)")[0].astype("Int64"),
        "seasons": df["duration"].where(df["type"] == "TV Show").str.extract(r"(\d+)")[0].astype("Int64"),
        "genre": df["listed_in"].str.split(",").str[0].str.strip(),
    }).dropna(subset=["title", "rating"])
    save(out, "ch01-netflix-titles.csv")


# ---------------------------------------------------------------- chapter 2
def ch02_adclick():
    df = pd.read_csv(fetch("marius2303/ad-click-prediction-dataset") / "ad_click_dataset.csv")
    # age, gender and browsing history are missing for about half of the rows:
    # the practice version keeps the three ad-context variables and complete rows only
    df = df[["full_name", "device_type", "ad_position", "time_of_day", "click"]].dropna()
    df = df.rename(columns={"full_name": "user"})
    save(df, "ch02-ad-click.csv")


# ---------------------------------------------------------------- chapter 3
def ch03_online_retail(n_customers=300, seed=3):
    df = pd.read_csv(fetch("carrie1/ecommerce-data") / "data.csv", encoding="ISO-8859-1",
                     dtype={"CustomerID": "Int64", "InvoiceNo": str, "StockCode": str})
    uk = df[(df["Country"] == "United Kingdom") & df["CustomerID"].notna()]
    rng = np.random.default_rng(seed)
    keep = rng.choice(np.sort(uk["CustomerID"].unique()), n_customers, replace=False)
    out = uk[uk["CustomerID"].isin(keep)].drop(columns="Country")
    out["InvoiceDate"] = pd.to_datetime(out["InvoiceDate"], format="%m/%d/%Y %H:%M")
    save(out, "ch03-online-retail-sample.csv")


# ---------------------------------------------------------------- chapter 4
def ch04_advertising():
    df = pd.read_csv(fetch("yasserh/advertising-sales-dataset") / "Advertising Budget and Sales.csv")
    df = df.drop(columns=df.columns[0])
    df.columns = ["TV", "radio", "newspaper", "sales"]
    save(df, "ch04-advertising.csv")


# ---------------------------------------------------------------- chapter 6
def ch06_bank(n=10_000, seed=6):
    df = pd.read_csv(fetch("prakharrathi25/banking-dataset-marketing-targets") / "train.csv", sep=";")
    cols = ["age", "job", "marital", "education", "balance", "housing", "loan",
            "contact", "campaign", "previous", "poutcome", "y"]
    out = df[cols].sample(n, random_state=seed).reset_index(drop=True)   # 'duration' left out on purpose
    out["y"] = (out["y"] == "yes").astype(int)
    save(out, "ch06-bank-marketing.csv")


# ---------------------------------------------------------------- chapter 7
def ch07_personality():
    df = pd.read_csv(fetch("imakash3011/customer-personality-analysis") / "marketing_campaign.csv", sep="\t")
    df = df.dropna(subset=["Income"])
    df["Age"] = 2014 - df["Year_Birth"]                      # data collected in 2014
    df = df[(df["Age"] < 90) & (df["Income"] < 200_000)]
    spend = df[[c for c in df.columns if c.startswith("Mnt")]].sum(axis=1)
    purchases = df[["NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases"]].sum(axis=1)
    out = pd.DataFrame({
        "Age": df["Age"], "Income": df["Income"],
        "Children": df["Kidhome"] + df["Teenhome"],
        "Spending": spend, "Recency": df["Recency"],
        "WebShare": (df["NumWebPurchases"] / purchases.replace(0, np.nan)).round(3).fillna(0),
        "DealsPurchases": df["NumDealsPurchases"],
    })
    save(out.reset_index(drop=True), "ch07-customer-personality.csv")


# ---------------------------------------------------------------- chapter 8
def ch08_groceries(top=30):
    df = pd.read_csv(fetch("heeraldedhia/groceries-dataset") / "Groceries_dataset.csv")
    df["basket"] = df["Member_number"].astype(str) + "_" + df["Date"]
    items = df["itemDescription"].value_counts().index[:top]
    out = (df[df["itemDescription"].isin(items)][["basket", "Member_number", "Date", "itemDescription"]]
           .drop_duplicates().rename(columns={"Member_number": "member", "Date": "date",
                                              "itemDescription": "item"}))
    save(out, "ch08-groceries-top30.csv")


# ---------------------------------------------------------------- chapter 9
def ch09_fashion(n_train=6000, n_test=1000, seed=9):
    p = fetch("zalando-research/fashionmnist")
    rng = np.random.default_rng(seed)
    arrays = {}
    for split, n in [("train", n_train), ("test", n_test)]:
        df = pd.read_csv(p / f"fashion-mnist_{split}.csv")
        df = df.iloc[rng.choice(len(df), n, replace=False)]
        arrays[f"X_{split}"] = df.drop(columns="label").to_numpy(np.uint8).reshape(-1, 28, 28)
        arrays[f"y_{split}"] = df["label"].to_numpy(np.uint8)
    path = OUT / "ch09-fashion-mnist-small.npz"
    np.savez_compressed(path, **arrays)
    print(f"{path.name:42s} {n_train}+{n_test} images  {path.stat().st_size / 1e6:5.2f} MB")


# --------------------------------------------------------------- chapter 10
def ch10_hillstrom():
    p = fetch("bofulee/kevin-hillstrom-minethatdata-e-mailanalytics")
    df = pd.read_csv(next(p.glob("*.csv")))
    df = df[df["segment"].isin(["Womens E-Mail", "No E-Mail"])].copy()
    df["treatment"] = (df["segment"] == "Womens E-Mail").astype(int)
    out = df[["recency", "history", "mens", "womens", "zip_code", "newbie", "channel",
              "treatment", "visit", "conversion", "spend"]]
    save(out.reset_index(drop=True), "ch10-hillstrom-womens.csv")


# --------------------------------------------------------------- chapter 11
def ch11_ab():
    df = pd.read_csv(fetch("faviovaz/marketing-ab-testing") / "marketing_AB.csv", index_col=0)
    df.columns = ["user_id", "group", "converted", "total_ads", "most_ads_day", "most_ads_hour"]
    df["converted"] = df["converted"].astype(int)
    out = (df.groupby(["group", "most_ads_day"])
             .agg(users=("converted", "size"), conversions=("converted", "sum")).reset_index())
    save(out, "ch11-ab-test-summary.csv")


# --------------------------------------------------------------- chapter 12
def ch12_ctr(n=30_000, seed=12):
    p = fetch("arashnic/ctr-in-advertisement")
    df = pd.read_csv(next(p.glob("Ad_click_prediction_train*.csv")), parse_dates=["DateTime"])
    df = df.dropna(subset=["gender", "age_level", "user_depth"]).sample(n, random_state=seed)
    out = pd.DataFrame({
        "date": df["DateTime"].dt.date, "hour": df["DateTime"].dt.hour,
        "product": df["product"], "campaign_id": df["campaign_id"], "webpage_id": df["webpage_id"],
        "gender": df["gender"], "age_level": df["age_level"].astype(int),
        "user_depth": df["user_depth"].astype(int), "is_click": df["is_click"],
    }).sort_values(["date", "hour"])
    save(out.reset_index(drop=True), "ch12-ad-clicks-sample.csv")


# --------------------------------------------------------------- chapter 13
def ch13_reviews(n_per_class=2000, seed=13):
    df = pd.read_csv(fetch("snap/amazon-fine-food-reviews") / "Reviews.csv",
                     usecols=["ProductId", "Score", "Time", "Summary", "Text"])
    df = df.drop_duplicates(subset=["Text"])
    df = df[df["Text"].str.len() <= 800]
    df["sentiment"] = np.select([df["Score"] >= 4, df["Score"] <= 2], ["positive", "negative"], "neutral")
    df = df[df["sentiment"] != "neutral"]
    out = df.groupby("sentiment").sample(n_per_class, random_state=seed)
    out = out.sample(frac=1, random_state=seed)[["Score", "sentiment", "Summary", "Text"]]
    save(out.reset_index(drop=True), "ch13-food-reviews-4k.csv")


# --------------------------------------------------------------- chapter 14
def ch14_products(per_cat=300, seed=14):
    p = fetch("asaniczka/amazon-products-dataset-2023-1-4m-products")
    cats = pd.read_csv(p / "amazon_categories.csv")
    wanted = ["Skin Care Products", "Men's Shoes", "Women's Handbags", "Vacuum Cleaners & Floor Care",
              "Headphones & Earbuds"]
    ids = cats[cats["category_name"].isin(wanted)]
    df = pd.read_csv(p / "amazon_products.csv",
                     usecols=["asin", "title", "stars", "reviews", "price", "category_id", "isBestSeller"])
    df = df[df["category_id"].isin(ids["id"]) & (df["reviews"] > 0) & (df["price"] > 0)]
    df = df.merge(ids.rename(columns={"id": "category_id", "category_name": "category"}), on="category_id")
    out = df.sample(frac=1, random_state=seed).groupby("category").head(per_cat)
    out = out.sort_values(["category", "asin"])
    out = out[["asin", "category", "title", "price", "stars", "reviews", "isBestSeller"]]
    save(out.reset_index(drop=True), "ch14-amazon-products.csv")


# --------------------------------------------------------------- chapter 15
def ch15_adult():
    df = pd.read_csv(fetch("uciml/adult-census-income") / "adult.csv").replace("?", np.nan).dropna()
    out = pd.DataFrame({
        "age": df["age"], "education_years": df["education.num"],
        "occupation": df["occupation"], "hours_per_week": df["hours.per.week"],
        "marital_status": df["marital.status"], "sex": df["sex"], "race": df["race"],
        "high_income": (df["income"] == ">50K").astype(int),
    })
    save(out.reset_index(drop=True), "ch15-adult-income.csv")


ALL = [ch01_netflix, ch02_adclick, ch03_online_retail, ch04_advertising, ch06_bank,
       ch07_personality, ch08_groceries, ch09_fashion, ch10_hillstrom, ch11_ab,
       ch12_ctr, ch13_reviews, ch14_products, ch15_adult]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, help="folder with already-downloaded Kaggle datasets")
    ap.add_argument("only", nargs="*", help="build only these (e.g. ch07_personality)")
    a = ap.parse_args()
    RAW = a.raw
    for f in ALL:
        if not a.only or f.__name__ in a.only:
            f()
