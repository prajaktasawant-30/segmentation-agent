"""
Customer & Product Segmentation Agent
======================================
A production-ready, reusable segmentation agent that data analysts and business
teams can run against any transactional dataset. Handles multi-source data
ingestion, automated cleaning, and produces actionable customer pyramids, RFM
segments, behavioral clusters, and product segments.

Dependencies: pandas, numpy, matplotlib, seaborn, scikit-learn, openpyxl
"""

import os
import logging
import warnings
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore", category=FutureWarning)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("SegmentationAgent")


class SegmentationAgent:
    """End-to-end customer & product segmentation agent."""

    # ------------------------------------------------------------------ #
    #  Initialisation                                                     #
    # ------------------------------------------------------------------ #
    def __init__(self, output_dir: str = "output"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.raw_datasets: dict[str, pd.DataFrame] = {}
        self.merged: pd.DataFrame | None = None
        self.cleaned: pd.DataFrame | None = None
        self.features: pd.DataFrame | None = None

        # Segmentation results
        self.rfm: pd.DataFrame | None = None
        self.clusters: pd.DataFrame | None = None
        self.pyramid: pd.DataFrame | None = None
        self.product_segments: pd.DataFrame | None = None
        self.churn_risk: pd.DataFrame | None = None
        self.lifecycle: pd.DataFrame | None = None

        self._log_steps: list[str] = []
        log.info("SegmentationAgent initialised  |  output -> %s", self.output_dir)

    # ------------------------------------------------------------------ #
    #  1. Multi-Source Data Ingestion                                     #
    # ------------------------------------------------------------------ #
    def ingest(self, sources: list) -> "SegmentationAgent":
        """Accept a list of file paths or DataFrames and load them."""
        for src in sources:
            if isinstance(src, pd.DataFrame):
                name = f"dataframe_{len(self.raw_datasets)}"
                df = src.copy()
            elif isinstance(src, (str, Path)):
                path = Path(src)
                name = path.stem
                df = self._read_file(path)
            else:
                raise ValueError(f"Unsupported source type: {type(src)}")
            self.raw_datasets[name] = df
            log.info("Ingested %-20s | %d rows × %d cols", name, len(df), len(df.columns))
        return self

    @staticmethod
    def _read_file(path: Path) -> pd.DataFrame:
        ext = path.suffix.lower()
        readers = {
            ".csv": pd.read_csv,
            ".xlsx": lambda p: pd.read_excel(p, engine="openpyxl"),
            ".xls": pd.read_excel,
            ".json": pd.read_json,
            ".parquet": pd.read_parquet,
        }
        reader = readers.get(ext)
        if reader is None:
            raise ValueError(f"Unsupported file type: {ext}")
        return reader(path)

    def merge(self, left: str, right: str, on: str | list, how: str = "left") -> "SegmentationAgent":
        """Merge two ingested datasets by name."""
        l_df = self.raw_datasets[left]
        r_df = self.raw_datasets[right]
        result = l_df.merge(r_df, on=on, how=how, suffixes=("", f"_{right}"))
        name = f"{left}_x_{right}"
        self.raw_datasets[name] = result
        self.merged = result
        log.info("Merged %s + %s -> %d rows (on=%s, how=%s)", left, right, len(result), on, how)
        return self

    def union(self, names: list[str]) -> "SegmentationAgent":
        """Stack compatible datasets vertically."""
        dfs = [self.raw_datasets[n] for n in names]
        result = pd.concat(dfs, ignore_index=True)
        name = "_union_".join(names)
        self.raw_datasets[name] = result
        self.merged = result
        log.info("Union of %s -> %d rows", names, len(result))
        return self

    def set_main(self, name: str | None = None) -> "SegmentationAgent":
        """Set a specific dataset (or the last merged one) as the working table."""
        if name:
            self.merged = self.raw_datasets[name].copy()
        elif self.merged is None:
            # Use the last ingested dataset if nothing merged
            self.merged = list(self.raw_datasets.values())[-1].copy()
        log.info("Working dataset set: %d rows × %d cols", len(self.merged), len(self.merged.columns))
        return self

    # ------------------------------------------------------------------ #
    #  2. Automated Cleaning Pipeline                                    #
    # ------------------------------------------------------------------ #
    def clean(self, df: pd.DataFrame | None = None) -> "SegmentationAgent":
        """Run the full automated cleaning pipeline."""
        data = df.copy() if df is not None else self.merged.copy()
        if data is None:
            raise ValueError("No data to clean. Call ingest() and merge()/set_main() first.")

        n0 = len(data)
        log.info("Cleaning pipeline started | %d rows × %d cols", n0, len(data.columns))

        # Standardise column names
        data.columns = [c.strip().lower().replace(" ", "_").replace("-", "_") for c in data.columns]

        # Parse dates
        data = self._parse_dates(data)

        # Convert currency strings
        data = self._convert_currency(data)

        # Type inference
        data = self._infer_types(data)

        # Drop high-null columns (>50 %)
        null_pct = data.isnull().mean()
        high_null = null_pct[null_pct > 0.5].index.tolist()
        if high_null:
            data.drop(columns=high_null, inplace=True)
            log.info("Dropped high-null columns: %s", high_null)

        # Fill remaining nulls
        for col in data.columns:
            if data[col].isnull().any():
                if data[col].dtype.kind in ("f", "i"):
                    data[col].fillna(data[col].median(), inplace=True)
                else:
                    mode_val = data[col].mode()
                    if len(mode_val):
                        data[col].fillna(mode_val.iloc[0], inplace=True)

        # Remove exact duplicates
        before_dup = len(data)
        data.drop_duplicates(inplace=True)
        log.info("Removed %d duplicate rows", before_dup - len(data))

        # Cap outliers (IQR) on numeric columns
        data = self._cap_outliers(data)

        self.cleaned = data.reset_index(drop=True)
        log.info("Cleaning done | %d -> %d rows", n0, len(self.cleaned))
        return self

    def _parse_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        for col in df.columns:
            if df[col].dtype == object:
                sample = df[col].dropna().head(50)
                try:
                    parsed = pd.to_datetime(sample, infer_datetime_format=True)
                    if parsed.notna().mean() > 0.8:
                        df[col] = pd.to_datetime(df[col], errors="coerce")
                        log.info("Parsed date column: %s", col)
                except Exception:
                    pass
        return df

    def _convert_currency(self, df: pd.DataFrame) -> pd.DataFrame:
        for col in df.select_dtypes(include="object").columns:
            sample = df[col].dropna().astype(str).head(20)
            if sample.str.match(r"^\s*[\$£€]\s*[\d,]+\.?\d*\s*$").mean() > 0.5:
                df[col] = df[col].astype(str).str.replace(r"[^\d.]", "", regex=True).astype(float)
                log.info("Converted currency column: %s", col)
        return df

    @staticmethod
    def _infer_types(df: pd.DataFrame) -> pd.DataFrame:
        for col in df.select_dtypes(include="object").columns:
            try:
                df[col] = pd.to_numeric(df[col])
            except (ValueError, TypeError):
                pass
        return df

    @staticmethod
    def _cap_outliers(df: pd.DataFrame) -> pd.DataFrame:
        for col in df.select_dtypes(include="number").columns:
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            if iqr == 0:
                continue
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            capped = df[col].clip(lower, upper)
            n_capped = (df[col] != capped).sum()
            if n_capped > 0:
                df[col] = capped
        return df

    # ------------------------------------------------------------------ #
    #  3. Transformation & Feature Engineering                           #
    # ------------------------------------------------------------------ #
    def transform(self, reference_date: str | None = None) -> "SegmentationAgent":
        """Auto-create features based on detected columns."""
        data = self.cleaned
        if data is None:
            raise ValueError("No cleaned data. Call clean() first.")

        # Auto-detect key columns
        cols = set(data.columns)
        cust_col = self._detect_col(cols, ["customer_id", "cust_id", "client_id", "user_id", "customerid"])
        date_col = self._detect_col(cols, ["order_date", "transaction_date", "date", "purchase_date", "trans_date"])
        amount_col = self._detect_col(cols, ["amount", "total", "revenue", "sales", "order_total", "total_amount", "spend"])
        product_col = self._detect_col(cols, ["product_id", "productid", "item_id", "sku", "product"])
        category_col = self._detect_col(cols, ["category", "product_category", "dept", "department"])
        channel_col = self._detect_col(cols, ["channel", "source", "medium", "platform"])
        order_col = self._detect_col(cols, ["order_id", "transaction_id", "trans_id", "invoice"])

        if cust_col is None:
            raise ValueError("Cannot find a customer ID column. Expected one of: customer_id, cust_id, etc.")

        if reference_date:
            ref = pd.Timestamp(reference_date)
        elif date_col:
            ref = data[date_col].max() + pd.Timedelta(days=1)
        else:
            ref = pd.Timestamp.now()

        log.info("Detected columns -> cust=%s  date=%s  amount=%s  product=%s", cust_col, date_col, amount_col, product_col)

        feats = data.groupby(cust_col).agg(**self._build_agg(data, cust_col, date_col, amount_col, product_col, order_col, category_col, channel_col, ref))

        # Tenure
        if date_col:
            first_purchase = data.groupby(cust_col)[date_col].min().rename("first_purchase")
            last_purchase = data.groupby(cust_col)[date_col].max().rename("last_purchase")
            feats = feats.join(first_purchase).join(last_purchase)
            feats["tenure_days"] = (ref - feats["first_purchase"]).dt.days

        feats = feats.reset_index()
        self.features = feats
        self._cust_col = cust_col
        self._date_col = date_col
        self._amount_col = amount_col
        self._product_col = product_col
        self._category_col = category_col
        self._ref_date = ref
        log.info("Feature engineering done | %d customers × %d features", len(feats), len(feats.columns))
        return self

    @staticmethod
    def _detect_col(cols: set, candidates: list[str]) -> str | None:
        for c in candidates:
            if c in cols:
                return c
        return None

    @staticmethod
    def _build_agg(data, cust_col, date_col, amount_col, product_col, order_col, category_col, channel_col, ref):
        agg = {}
        if date_col:
            agg["recency"] = (date_col, lambda x: (ref - x.max()).days)
        if amount_col:
            agg["monetary"] = (amount_col, "sum")
            agg["avg_order_value"] = (amount_col, "mean")
        if order_col:
            agg["frequency"] = (order_col, "nunique")
        elif date_col:
            agg["frequency"] = (date_col, "count")
        if product_col:
            agg["product_diversity"] = (product_col, "nunique")
        if category_col:
            agg["category_diversity"] = (category_col, "nunique")
        if channel_col:
            agg["channel_count"] = (channel_col, "nunique")
        return agg

    # ------------------------------------------------------------------ #
    #  4. Segmentation Engines                                           #
    # ------------------------------------------------------------------ #
    def segment_rfm(self) -> pd.DataFrame:
        """RFM scoring with named segments."""
        df = self._require_features().copy()
        needed = {"recency", "frequency", "monetary"}
        if not needed.issubset(df.columns):
            log.warning("RFM requires recency, frequency, monetary. Skipping.")
            return pd.DataFrame()

        for dim in ["recency", "frequency", "monetary"]:
            col = f"{dim}_score"
            if dim == "recency":
                df[col] = pd.qcut(df[dim], 5, labels=[5, 4, 3, 2, 1], duplicates="drop").astype(int)
            else:
                df[col] = pd.qcut(df[dim].rank(method="first"), 5, labels=[1, 2, 3, 4, 5], duplicates="drop").astype(int)

        df["rfm_score"] = df["recency_score"] * 100 + df["frequency_score"] * 10 + df["monetary_score"]

        def _label(row):
            r, f, m = row["recency_score"], row["frequency_score"], row["monetary_score"]
            if r >= 4 and f >= 4 and m >= 4:
                return "Champions"
            if r >= 3 and f >= 3 and m >= 3:
                return "Loyal"
            if r >= 4 and f <= 2:
                return "New Customers"
            if r >= 3 and f >= 3 and m <= 2:
                return "Potential Loyalists"
            if r <= 2 and f >= 3 and m >= 3:
                return "At Risk"
            if r <= 2 and f >= 4:
                return "Cant Lose Them"
            if r <= 2 and f <= 2:
                return "Lost"
            return "Need Attention"

        df["rfm_segment"] = df.apply(_label, axis=1)
        self.rfm = df
        log.info("RFM segmentation done | segments: %s", df["rfm_segment"].value_counts().to_dict())
        return df

    def segment_clusters(self, n_clusters: int | str = "auto", max_k: int = 10) -> pd.DataFrame:
        """K-Means clustering with optional auto-elbow detection."""
        df = self._require_features().copy()
        num_cols = df.select_dtypes(include="number").columns.tolist()
        num_cols = [c for c in num_cols if c != self._cust_col]
        if len(num_cols) < 2:
            log.warning("Not enough numeric features for clustering. Skipping.")
            return pd.DataFrame()

        X = df[num_cols].fillna(0)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        if n_clusters == "auto":
            n_clusters = self._find_elbow(X_scaled, max_k)
            log.info("Auto-detected optimal clusters: %d", n_clusters)

        km = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
        df["cluster"] = km.fit_predict(X_scaled)

        # PCA for visualisation
        if X_scaled.shape[1] >= 2:
            pca = PCA(n_components=2, random_state=42)
            coords = pca.fit_transform(X_scaled)
            df["pca_1"] = coords[:, 0]
            df["pca_2"] = coords[:, 1]

        self.clusters = df
        log.info("Cluster segmentation done | k=%d", n_clusters)
        return df

    @staticmethod
    def _find_elbow(X, max_k: int) -> int:
        max_k = min(max_k, len(X) - 1, 10)
        if max_k < 2:
            return 2
        inertias = []
        K = range(2, max_k + 1)
        for k in K:
            inertias.append(KMeans(n_clusters=k, n_init=10, random_state=42).fit(X).inertia_)
        # Simple elbow: largest second derivative
        diffs = np.diff(inertias)
        diffs2 = np.diff(diffs)
        best = int(np.argmax(diffs2)) + 2  # offset for range starting at 2
        return max(best, 2)

    def segment_pyramid(self) -> pd.DataFrame:
        """Customer value pyramid based on revenue deciles."""
        df = self._require_features().copy()
        if "monetary" not in df.columns:
            log.warning("Pyramid requires monetary column. Skipping.")
            return pd.DataFrame()

        df["revenue_decile"] = pd.qcut(df["monetary"].rank(method="first"), 10, labels=range(1, 11)).astype(int)

        def _tier(d):
            if d >= 9:
                return "Platinum"
            if d >= 7:
                return "Gold"
            if d >= 4:
                return "Silver"
            return "Bronze"

        df["pyramid_tier"] = df["revenue_decile"].apply(_tier)
        self.pyramid = df
        log.info("Pyramid segmentation done | %s", df["pyramid_tier"].value_counts().to_dict())
        return df

    def segment_products(self) -> pd.DataFrame:
        """Product affinity segments using purchase co-occurrence."""
        data = self.cleaned
        if data is None or self._product_col is None:
            log.warning("Product segmentation requires cleaned data with product column. Skipping.")
            return pd.DataFrame()

        cust = self._cust_col
        prod = self._product_col

        # Build basket-level co-occurrence
        baskets = data.groupby(cust)[prod].apply(set)
        co = {}
        for items in baskets:
            if len(items) < 2:
                continue
            for a, b in combinations(sorted(items), 2):
                co[(a, b)] = co.get((a, b), 0) + 1

        if not co:
            log.warning("No product co-occurrences found. Skipping product segmentation.")
            return pd.DataFrame()

        co_df = pd.DataFrame(
            [(a, b, c) for (a, b), c in co.items()],
            columns=["product_a", "product_b", "co_count"],
        ).sort_values("co_count", ascending=False)

        # Product-level stats
        prod_stats = data.groupby(prod).agg(
            total_revenue=(self._amount_col, "sum") if self._amount_col else (prod, "count"),
            unique_customers=(cust, "nunique"),
            order_count=(cust, "count"),
        ).reset_index()

        prod_stats["revenue_rank"] = prod_stats["total_revenue"].rank(ascending=False, method="dense").astype(int)

        def _prod_tier(rank, n):
            pct = rank / n
            if pct <= 0.1:
                return "Star"
            if pct <= 0.3:
                return "Strong"
            if pct <= 0.6:
                return "Core"
            return "Long Tail"

        n_prods = len(prod_stats)
        prod_stats["product_tier"] = prod_stats["revenue_rank"].apply(lambda r: _prod_tier(r, n_prods))

        self.product_segments = prod_stats
        self._co_occurrence = co_df
        log.info("Product segmentation done | %d products, %d co-occurrence pairs", len(prod_stats), len(co_df))
        return prod_stats

    def segment_churn_risk(self) -> pd.DataFrame:
        """Rule-based churn risk scoring."""
        df = self._require_features().copy()
        if "recency" not in df.columns or "frequency" not in df.columns:
            log.warning("Churn risk requires recency and frequency. Skipping.")
            return pd.DataFrame()

        # Normalise to 0-100
        r_max = df["recency"].max() or 1
        f_max = df["frequency"].max() or 1

        df["recency_norm"] = df["recency"] / r_max * 100
        df["frequency_norm"] = (1 - df["frequency"] / f_max) * 100  # low freq = high risk

        df["churn_score"] = (df["recency_norm"] * 0.6 + df["frequency_norm"] * 0.4).round(1)

        def _risk(score):
            if score >= 70:
                return "High"
            if score >= 40:
                return "Medium"
            return "Low"

        df["churn_risk"] = df["churn_score"].apply(_risk)
        self.churn_risk = df
        log.info("Churn risk scoring done | %s", df["churn_risk"].value_counts().to_dict())
        return df

    def segment_lifecycle(self, thresholds: dict | None = None) -> pd.DataFrame:
        """Lifecycle segmentation: New / Active / Lapsing / Dormant / Churned."""
        df = self._require_features().copy()
        if "recency" not in df.columns:
            log.warning("Lifecycle requires recency. Skipping.")
            return pd.DataFrame()

        t = thresholds or {"new": 30, "active": 90, "lapsing": 180, "dormant": 365}

        def _stage(r):
            if r <= t["new"]:
                return "New"
            if r <= t["active"]:
                return "Active"
            if r <= t["lapsing"]:
                return "Lapsing"
            if r <= t["dormant"]:
                return "Dormant"
            return "Churned"

        tenure = df.get("tenure_days")
        df["lifecycle"] = df["recency"].apply(_stage)
        # Override: if tenure < 30 and recency < 30, they are New regardless
        if tenure is not None:
            df.loc[(tenure <= t["new"]) & (df["recency"] <= t["new"]), "lifecycle"] = "New"

        self.lifecycle = df
        log.info("Lifecycle segmentation done | %s", df["lifecycle"].value_counts().to_dict())
        return df

    # ------------------------------------------------------------------ #
    #  5. Output Generation                                              #
    # ------------------------------------------------------------------ #
    def generate_report(self) -> "SegmentationAgent":
        """Produce CSVs, PNGs, and executive summary."""
        log.info("Generating report ...")

        # CSV exports
        self._save_csv(self.rfm, "customer_segments.csv", "RFM")
        self._save_csv(self.pyramid, "customer_pyramid.csv", "Pyramid")
        self._save_csv(self.product_segments, "product_segments.csv", "Product")
        self._save_csv(self.clusters, "cluster_segments.csv", "Clusters")
        self._save_csv(self.churn_risk, "churn_risk.csv", "Churn Risk")
        self._save_csv(self.lifecycle, "lifecycle_segments.csv", "Lifecycle")

        # Visualisations
        self._plot_pyramid()
        self._plot_rfm_heatmap()
        self._plot_cluster_scatter()
        self._plot_segment_distributions()
        self._plot_churn_distribution()

        # Executive summary
        self._write_executive_summary()

        log.info("Report saved to %s", self.output_dir)
        return self

    def get_segment_profiles(self) -> pd.DataFrame:
        """Return segment-level KPIs."""
        if self.rfm is None:
            return pd.DataFrame()
        num_cols = [c for c in ["monetary", "frequency", "recency", "avg_order_value"] if c in self.rfm.columns]
        profiles = self.rfm.groupby("rfm_segment")[num_cols].agg(["mean", "median", "count"])
        profiles.columns = ["_".join(c) for c in profiles.columns]
        return profiles.sort_values("monetary_mean", ascending=False) if "monetary_mean" in profiles.columns else profiles

    def recommend_actions(self) -> pd.DataFrame:
        """Map each segment to recommended business actions."""
        actions = {
            "Champions": ("Retain", "Exclusive rewards, early access, loyalty program upgrades"),
            "Loyal": ("Upsell", "Cross-sell higher-value products, referral program"),
            "Potential Loyalists": ("Grow", "Membership offers, personalised recommendations"),
            "New Customers": ("Onboard", "Welcome series, first-purchase discount on next order"),
            "Need Attention": ("Re-engage", "Personalised win-back emails, limited-time offers"),
            "At Risk": ("Retain", "Urgent outreach, satisfaction survey, special offers"),
            "Cant Lose Them": ("Rescue", "Personal call, premium support, tailored recovery offer"),
            "Lost": ("Reactivate", "Deep discount, brand reminder campaign, feedback request"),
            "Platinum": ("Protect", "Dedicated account manager, VIP events"),
            "Gold": ("Grow", "Upgrade incentives, bundled offers"),
            "Silver": ("Develop", "Volume discounts, product education"),
            "Bronze": ("Evaluate", "Low-cost engagement, self-service content"),
            "High": ("Prevent churn", "Immediate outreach, retention offer"),
            "Medium": ("Monitor", "Engagement nudges, satisfaction check"),
            "Low": ("Nurture", "Maintain relationship, standard engagement"),
        }
        rows = []
        for seg, (action, detail) in actions.items():
            rows.append({"segment": seg, "action_type": action, "recommendation": detail})
        rec_df = pd.DataFrame(rows)
        rec_df.to_csv(self.output_dir / "recommendations.csv", index=False)
        log.info("Recommendations exported.")
        return rec_df

    # --- Internal helpers ------------------------------------------------

    def _require_features(self) -> pd.DataFrame:
        if self.features is None:
            raise ValueError("No features. Call transform() first.")
        return self.features

    def _save_csv(self, df: pd.DataFrame | None, name: str, label: str):
        if df is not None and len(df):
            df.to_csv(self.output_dir / name, index=False)
            log.info("Saved %s -> %s (%d rows)", label, name, len(df))

    # --- Plotting --------------------------------------------------------

    def _plot_pyramid(self):
        if self.pyramid is None:
            return
        order = ["Platinum", "Gold", "Silver", "Bronze"]
        counts = self.pyramid["pyramid_tier"].value_counts().reindex(order).fillna(0)
        fig, ax = plt.subplots(figsize=(8, 5))
        colors = ["#6C3483", "#F39C12", "#BDC3C7", "#CD7F32"]
        bars = ax.barh(counts.index, counts.values, color=colors)
        ax.set_xlabel("Number of Customers")
        ax.set_title("Customer Value Pyramid")
        for bar, v in zip(bars, counts.values):
            ax.text(bar.get_width() + 5, bar.get_y() + bar.get_height() / 2, f"{int(v)}", va="center")
        plt.tight_layout()
        fig.savefig(self.output_dir / "pyramid.png", dpi=150)
        plt.close(fig)

    def _plot_rfm_heatmap(self):
        if self.rfm is None:
            return
        pivot = self.rfm.groupby(["recency_score", "frequency_score"]).size().unstack(fill_value=0)
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(pivot, annot=True, fmt="d", cmap="YlOrRd", ax=ax)
        ax.set_title("RFM Heatmap (Recency × Frequency)")
        ax.set_ylabel("Recency Score")
        ax.set_xlabel("Frequency Score")
        plt.tight_layout()
        fig.savefig(self.output_dir / "rfm_heatmap.png", dpi=150)
        plt.close(fig)

    def _plot_cluster_scatter(self):
        if self.clusters is None or "pca_1" not in self.clusters.columns:
            return
        fig, ax = plt.subplots(figsize=(9, 6))
        scatter = ax.scatter(
            self.clusters["pca_1"],
            self.clusters["pca_2"],
            c=self.clusters["cluster"],
            cmap="Set2",
            alpha=0.6,
            s=15,
        )
        ax.set_title("Customer Clusters (PCA projection)")
        ax.set_xlabel("PC 1")
        ax.set_ylabel("PC 2")
        plt.colorbar(scatter, ax=ax, label="Cluster")
        plt.tight_layout()
        fig.savefig(self.output_dir / "clusters.png", dpi=150)
        plt.close(fig)

    def _plot_segment_distributions(self):
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        idx = 0
        if self.rfm is not None:
            self.rfm["rfm_segment"].value_counts().plot.bar(ax=axes[idx], color="steelblue")
            axes[idx].set_title("RFM Segments")
            axes[idx].tick_params(axis="x", rotation=45)
            idx += 1
        if self.lifecycle is not None:
            order = ["New", "Active", "Lapsing", "Dormant", "Churned"]
            self.lifecycle["lifecycle"].value_counts().reindex(order).dropna().plot.bar(ax=axes[idx], color="seagreen")
            axes[idx].set_title("Lifecycle Stages")
            idx += 1
        if self.churn_risk is not None:
            order = ["Low", "Medium", "High"]
            self.churn_risk["churn_risk"].value_counts().reindex(order).dropna().plot.bar(ax=axes[idx], color="tomato")
            axes[idx].set_title("Churn Risk")
            idx += 1
        # Hide unused axes
        for j in range(idx, 3):
            axes[j].set_visible(False)
        plt.tight_layout()
        fig.savefig(self.output_dir / "segment_distributions.png", dpi=150)
        plt.close(fig)

    def _plot_churn_distribution(self):
        if self.churn_risk is None:
            return
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(self.churn_risk["churn_score"], bins=30, color="salmon", edgecolor="white")
        ax.set_title("Churn Score Distribution")
        ax.set_xlabel("Churn Score")
        ax.set_ylabel("Customers")
        plt.tight_layout()
        fig.savefig(self.output_dir / "churn_distribution.png", dpi=150)
        plt.close(fig)

    def _write_executive_summary(self):
        lines = ["=" * 60, "  CUSTOMER SEGMENTATION -- EXECUTIVE SUMMARY", "=" * 60, ""]

        if self.features is not None:
            lines.append(f"Total customers analysed: {len(self.features):,}")
        if self.cleaned is not None:
            lines.append(f"Total transactions: {len(self.cleaned):,}")

        if self.rfm is not None:
            lines += ["", "--- RFM Segments ---"]
            for seg, cnt in self.rfm["rfm_segment"].value_counts().items():
                pct = cnt / len(self.rfm) * 100
                lines.append(f"  {seg:25s}: {cnt:>6,} ({pct:.1f}%)")

        if self.pyramid is not None:
            lines += ["", "--- Customer Pyramid ---"]
            for tier in ["Platinum", "Gold", "Silver", "Bronze"]:
                subset = self.pyramid[self.pyramid["pyramid_tier"] == tier]
                if len(subset) and "monetary" in subset.columns:
                    rev = subset["monetary"].sum()
                    lines.append(f"  {tier:10s}: {len(subset):>6,} customers  |  ${rev:>12,.0f} revenue")

        if self.churn_risk is not None:
            high = (self.churn_risk["churn_risk"] == "High").sum()
            pct = high / len(self.churn_risk) * 100
            lines += ["", f"High churn-risk customers: {high:,} ({pct:.1f}%)"]

        if self.lifecycle is not None:
            lines += ["", "--- Lifecycle ---"]
            for stage, cnt in self.lifecycle["lifecycle"].value_counts().items():
                lines.append(f"  {stage:10s}: {cnt:>6,}")

        lines += [
            "",
            "--- Key Recommendations ---",
            "1. Champions & Loyal: Protect revenue with exclusive rewards.",
            "2. At Risk / Cant Lose: Urgent win-back campaigns.",
            "3. New Customers: Nurture with onboarding sequences.",
            "4. Lost: Test reactivation offers; evaluate cost-to-serve.",
            "",
            "=" * 60,
        ]

        text = "\n".join(lines)
        (self.output_dir / "executive_summary.txt").write_text(text)
        log.info("Executive summary written.")

    # ------------------------------------------------------------------ #
    #  Convenience: run all                                              #
    # ------------------------------------------------------------------ #
    def run_all(self, sources: list, reference_date: str | None = None) -> "SegmentationAgent":
        """One-call convenience: ingest -> clean -> transform -> segment -> report."""
        self.ingest(sources)
        # Auto-merge if multiple sources have join keys
        names = list(self.raw_datasets.keys())
        if len(names) >= 2:
            self._auto_merge(names)
        self.set_main()
        self.clean()
        self.transform(reference_date=reference_date)
        self.segment_rfm()
        self.segment_clusters()
        self.segment_pyramid()
        self.segment_products()
        self.segment_churn_risk()
        self.segment_lifecycle()
        self.generate_report()
        self.recommend_actions()
        return self

    def _auto_merge(self, names: list[str]):
        """Attempt to merge datasets on shared columns."""
        base = names[0]
        for other in names[1:]:
            left_cols = set(self.raw_datasets[base].columns)
            right_cols = set(self.raw_datasets[other].columns)
            shared = left_cols & right_cols
            if shared:
                # Prefer ID columns
                join_col = None
                for candidate in sorted(shared):
                    if "id" in candidate.lower():
                        join_col = candidate
                        break
                if join_col is None:
                    join_col = sorted(shared)[0]
                self.merge(base, other, on=join_col, how="left")
                base = f"{base}_x_{other}"
        log.info("Auto-merge complete -> working dataset: %s", base)
