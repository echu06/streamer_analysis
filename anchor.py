import pandas as pd
import numpy as np

# -------------------------
# Load data
# -------------------------
streamer_data = pd.read_csv("~/Downloads/sullygnome_channel_games_long.csv")

df = streamer_data.groupby("channel_name", as_index=False).agg({
    "avg_viewers": "mean",
    "watch_time": "sum",
    "stream_time": "sum"
})

channels = df["channel_name"].values
n = len(channels)

# -------------------------
# Precompute weights
# -------------------------
stream_weights = df["stream_time"].values
stream_weights = stream_weights / stream_weights.sum()

stay_base = df["stream_time"].values / df["stream_time"].max()

gamma = 0.2  # return-to-anchor strength


# -------------------------
# Build transition matrix (FAST VECTORISED VERSION)
# -------------------------
def build_transition_matrix(anchor_idx):
    P = np.zeros((n, n))

    stay = np.minimum(0.8, stay_base)
    return_anchor = np.minimum(gamma, 1 - stay)
    remaining = 1 - stay - return_anchor

    for i in range(n):
        # self-loop
        P[i, i] = stay[i]

        # return to anchor
        P[i, anchor_idx] = return_anchor[i]

        # distribute remaining mass across all channels
        P[i, :] += remaining[i] * stream_weights

        # correct double-counting
        P[i, i] = stay[i]
        P[i, anchor_idx] = return_anchor[i]

    # numerical safety
    P = np.clip(P, 0, None)
    P = P / P.sum(axis=1, keepdims=True)

    return P


# -------------------------
# Fast stationary distribution (POWER ITERATION)
# -------------------------
def get_stationary_distribution(P, tol=1e-10, max_iter=2000):
    pi = np.ones(P.shape[0]) / P.shape[0]

    for _ in range(max_iter):
        new_pi = pi @ P
        if np.linalg.norm(new_pi - pi) < tol:
            break
        pi = new_pi

    return pi


# -------------------------
# Run model for ALL anchors
# -------------------------
all_results = []

for anchor_idx in range(n):
    anchor_name = channels[anchor_idx]

    P = build_transition_matrix(anchor_idx)
    stationary = get_stationary_distribution(P)

    temp_df = pd.DataFrame({
        "channel": channels,
        "stationary_share": stationary,
        "anchor": anchor_name
    })

    all_results.append(temp_df)

final_results = pd.concat(all_results, ignore_index=True)


# -------------------------
# Example outputs
# -------------------------

print("\nTop channels overall (average across anchors):")
avg_results = final_results.groupby("channel")["stationary_share"].mean()
print(avg_results.sort_values(ascending=False).head(10))

print("\nDone.")


#1. Top channels when a specific anchor is chosen
anchor_example = channels[0]

print(
    final_results[final_results["anchor"] == anchor_example]
    .sort_values("stationary_share", ascending=False)
    .head(10)
)
#2. Average performance across all anchors
avg_results = final_results.groupby("channel")["stationary_share"].mean().reset_index()
avg_results = avg_results.sort_values(by="stationary_share", ascending=False)

print(avg_results.head(10))
#3. How much each channel benefits from being the anchor
anchor_effect = final_results[final_results["channel"] == final_results["anchor"]]
anchor_effect = anchor_effect[["channel", "stationary_share"]]
anchor_effect = anchor_effect.sort_values(by="stationary_share", ascending=False)

print(anchor_effect.head(10))