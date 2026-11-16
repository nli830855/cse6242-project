import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from pyproj import Transformer

def summarize(sample, labels, quarter):
    d = sample.assign(label=labels)
    d = d[d["label"] != -1]
    out = d.groupby("label").agg(
        n=("x", "size"), cx=("x", "mean"), cy=("y", "mean")
    ).reset_index()
    out["quarter"] = quarter
    return out

df = pd.read_parquet("data/incidents.parquet")

df = df[["date", "year", "month", "lat", "lon"]].dropna()

# Convert coordinates from lat/lon degrees to feet (EPSG:2276)
tf = Transformer.from_crs("EPSG:4326", "EPSG:2276", always_xy=True)
df["x"], df["y"] = tf.transform(df["lon"].to_numpy(), df["lat"].to_numpy())

# Split the data into quarters
df["quarter"] = pd.to_datetime(df["date"]).dt.to_period("Q")

# Filter June 2014 to present
df = df[df["quarter"] > pd.Period("2014Q2", freq='Q')]
counts = df["quarter"].value_counts().sort_index()

eps = 1700
ms_ref = 200
n_ref = counts.median()

# for eps in [1300, 1400, 1500, 1600, 1700, 1800, 1900]:
# for ms in [150, 155, 160, 165, 170, 175, 180]:
frames = []    
for quarter, sample in df.groupby("quarter"):
    print(f"Clustering for quarter {quarter}...")

    ms_q = round(ms_ref * len(sample)/n_ref)
    labels = DBSCAN(eps=eps, min_samples=ms_q).fit_predict(sample[["x", "y"]])

    plot_df = sample.assign(label=labels)

    noise = plot_df[plot_df.label == -1]
    clustered = plot_df[plot_df.label != -1]

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(noise.x, noise.y, s=3, c="lightgray", label="noise")
    ax.scatter(clustered.x, clustered.y, s=6, c=clustered.label, cmap="tab20")
    ax.add_patch(plt.Circle((clustered.x.iloc[0], clustered.y.iloc[0]), eps, fill=False, color="red"))  # eps for scale
    ax.set_aspect("equal")  # both axes are feet, so circles must look like circles
    ax.set_title(f"DBSCAN Clustering (eps={eps}, min_samples={ms_q}) for quarter {quarter}")
    ax.legend()
    plt.savefig(f"cluster_figs/clusters{quarter}.png", bbox_inches="tight", dpi=300)
    frames.append(summarize(sample, labels, quarter))
    if quarter == pd.Period("2023Q4", freq='Q'):
        break

centroids = pd.concat(frames, ignore_index=True)



