import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from pyproj import Transformer
from shapely.geometry import MultiPoint
import json
from shapely.ops import transform

to_ft = Transformer.from_crs("EPSG:4326", "EPSG:2276", always_xy=True)
to_ll = Transformer.from_crs("EPSG:2276", "EPSG:4326", always_xy=True)

def calculate_centroids(clusters, quarter):
    out = clusters.groupby("label2").agg(
        n=("x", "size"), cx=("x", "mean"), cy=("y", "mean")
    ).reset_index()
    out["quarter"] = quarter
    return out

def calculate_boundaries(clusters, quarter):
    rows = []
    for label, group in clusters.groupby("label2"):
        pts = MultiPoint(group[["x", "y"]].drop_duplicates().to_numpy())
        hull = pts.convex_hull
        rows.append((quarter, label, hull))
    return pd.DataFrame(rows, columns=["quarter", "label2", "hull"])

def cluster_quarters(df, eps=1700, ms_ref=220, n_ref=None, plot=False):
    c_frames = []
    b_frames = []

    for quarter, sample in df.groupby("quarter"):
        print(f"Clustering for quarter {quarter}...")

        ms_q = round(ms_ref * len(sample)/n_ref)
        labels = DBSCAN(eps=eps, min_samples=ms_q).fit_predict(sample[["x", "y"]])

        # Attach labels to the sample for visualization
        labelled_pts = sample.assign(label=labels)

        noise = labelled_pts[labelled_pts.label == -1]
        clusters = labelled_pts[labelled_pts.label != -1].copy()

        # Second round to merge clusters that are close together
        clusters["label2"] = DBSCAN(eps=eps*1.3, min_samples=1).fit_predict(clusters[["x", "y"]])

        # Simple visualization of clusters for each quarter for tuning hyperparameters
        if plot:
            fig, ax = plt.subplots(figsize=(8, 8))
            ax.scatter(noise.x, noise.y, s=3, c="lightgray", label="noise")
            ax.scatter(clusters.x, clusters.y, s=6, c=clusters.label, cmap="tab20")
            ax.set_aspect("equal")  # both axes are feet, so circles must look like circles
            ax.set_title(f"DBSCAN Clustering (eps={eps}, min_samples={ms_q}) for quarter {quarter}")
            ax.legend()
            plt.savefig(f"cluster_figs/clusters{quarter}.png", bbox_inches="tight", dpi=300)
            plt.close()

        c_frames.append(calculate_centroids(clusters, quarter))
        b_frames.append(calculate_boundaries(clusters, quarter))
        if quarter == pd.Period("2026Q2", freq='Q'):
            break

    centroids = pd.concat(c_frames, ignore_index=True)
    boundaries = pd.concat(b_frames, ignore_index=True)

    cb = pd.merge(centroids, boundaries, on=["quarter", "label2"], how="left")

    return cb

# One plot for each quarter, showing the centroids and boundaries of the clusters
def plot_clusters(cb):
    lo, hi = 0.005, 0.995                      # trim stray outliers
    xmin, xmax = cb["cx"].quantile([lo, hi])
    ymin, ymax = cb["cy"].quantile([lo, hi])

    padx, pady = 0.03 * (xmax - xmin), 0.03 * (ymax - ymin)
    XLIM = (xmin - padx, xmax + padx)
    YLIM = (ymin - pady, ymax + pady)

    for quarter, group in cb.groupby("quarter"):
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.scatter(group.cx, group.cy, s=50, label=f"{quarter} (n={len(group)})")
        for _, row in group.iterrows():
            x, y = row.hull.exterior.xy
            ax.plot(x, y, label=f"{quarter} (label={row.label2})")
        ax.set_xlim(XLIM)
        ax.set_ylim(YLIM)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"DBSCAN Clusters {quarter}")
        plt.savefig(f"cluster_figs/centroids_boundaries_{quarter}.png", bbox_inches="tight", dpi=300)
        plt.close()

def clean_split(df):
    df = df[["date", "year", "month", "lat", "lon"]].dropna()

    # Convert coordinates from lat/lon degrees to feet (EPSG:2276)
    df["x"], df["y"] = to_ft.transform(df["lon"].to_numpy(), df["lat"].to_numpy())

    # Split the data into quarters
    df["quarter"] = pd.to_datetime(df["date"]).dt.to_period("Q")

    # Filter June 2014 to present
    df = df[df["quarter"] > pd.Period("2014Q2", freq='Q')]

    return df

def hull_to_json(hull):
    ll = transform(to_ll.transform, hull)
    return json.dumps([[round(x, 6), round(y, 6)] for x, y in ll.exterior.coords])
    
df = pd.read_parquet("data/incidents.parquet")

df = clean_split(df)

counts = df["quarter"].value_counts().sort_index()
n_ref = counts.median()

cb = cluster_quarters(df, n_ref=n_ref)

out = cb.dropna(subset=["hull"]).copy()
out["polygon"] = out["hull"].map(hull_to_json)
out["lon"], out["lat"] = to_ll.transform(out["cx"].to_numpy(), out["cy"].to_numpy())
out["quarter"] = out["quarter"].astype(str)
out = out.drop(columns=["hull"])

print(out[["lat", "lon"]].describe().loc[["min", "max"]])
out.to_parquet("data/cluster_summary.parquet", index=False)

plot_clusters(cb)