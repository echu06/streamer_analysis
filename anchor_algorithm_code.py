import networkx as nx 
import pandas as pd
import numpy as np
from anchor_function import build_network_and_rank
from tqdm import tqdm


# ----------------------
# Data Management:
# ----------------------
streamer_data = pd.read_csv("sullygnome_channel_games_long.csv")
streamer_data = streamer_data[streamer_data['game']!='Just Chatting'].reset_index()
streamer_data.drop("index", axis = 1)

# Step 1: Precompute ALL streamers' game sets ONCE upfront
streamer_games = {
    streamer: set(games)
    for streamer, games in streamer_data.groupby("channel_name")["game"]
}



# ----------------------
# Neighborhood Matching
# ----------------------

neighbor_map = {}

for streamer, my_games in streamer_games.items():
    neighbors = [
        other for other, their_games in streamer_games.items()
        if other != streamer and my_games & their_games  # set intersection
    ]
    neighbor_map[streamer] = neighbors

# Convert neighbor_map to a DataFrame for merging
neighbor_df = pd.DataFrame([
    {"channel_name": streamer, "neighbors": neighbors}
    for streamer, neighbors in neighbor_map.items()
])


# ----------------------
# Merging:
# ----------------------
streamer_data_full = streamer_data.merge(neighbor_df, 
                                         on="channel_name", 
                                         how="left")
print(streamer_data_full.head())


# ----------------------
# Streamer's Streaming Time Outside:
# ----------------------
streamtime_lookup = streamer_data_full.groupby("channel_name")["stream_time"].sum().to_dict()

neighbor_streamtime = {
    streamer: sum(streamtime_lookup[n] for n in neighbors)
    for streamer, neighbors in neighbor_map.items()
}

# Step 3: Merge onto df as a new column
streamtime_df = pd.DataFrame([
    {"channel_name": streamer, "outside_streamtime": total}
    for streamer, total in neighbor_streamtime.items()
])


# ----------------------
# Streamer's Streaming Total:
# ----------------------

streamer_data_full = streamer_data_full.merge(streamtime_df, 
                                              on="channel_name", 
                                              how="left")


streamer_data_full["total_streamtime"] = streamer_data_full["channel_name"].map(streamtime_lookup)



# ----------------------
# Edge List Creation
# ----------------------

rows = []
for streamer, neighbors in neighbor_map.items():
    my_outside_streamtime = neighbor_streamtime[streamer]
    
    for neighbor in neighbors:
        edge_weight = streamtime_lookup[neighbor] / my_outside_streamtime if my_outside_streamtime != 0 else 0
        
        rows.append({
            "source": streamer,
            "target": neighbor,
            "weight": edge_weight
        })

edge_list = pd.DataFrame(rows)

edge_list.to_csv("twitch_edge_list.csv")
streamer_data_full.to_csv("streamer_data_full.csv")




# --------------------------------------------
# Ergodic Chain Loop for Different Alpha
# --------------------------------------------


alpha_values = range(1, 40, 1) 

alpha_results = []

for alpha in tqdm(alpha_values, desc="Running Page Rank Algorithm for Full Data"):
    _, _, pagerank_df = build_network_and_rank(
        streamer_data_full.copy(),
        {k: v.copy() for k, v in neighbor_map.items()},  # deep copy to avoid mutation
        streamtime_lookup.copy(),
        streamer_games.copy(),
        alpha=alpha
    )
    pagerank_df = pagerank_df.rename(columns={"pagerank": f"alpha_{alpha}"})
    alpha_results.append(pagerank_df)

# Merge all results into one wide dataframe
alpha_sensitivity_df = pd.concat(alpha_results, axis=1)
alpha_sensitivity_df.index.name = "channel_name"

print(alpha_sensitivity_df.head())
alpha_sensitivity_df.to_csv("alpha_sensitivity_full.csv")




# ----------------------
# Markov Chain:
# ----------------------


# G = nx.from_pandas_edgelist(
#     edge_list,
#     source="source",
#     target="target",
#     edge_attr="weight",
#     create_using=nx.DiGraph()
# )


# page_rank_results = nx.pagerank(G)
# pagerank_df = pd.DataFrame.from_dict(page_rank_results, 
#                                      orient="index", 
#                                      columns=["pagerank"])
# pagerank_df.index.name = "channel_name"
# pagerank_df = pagerank_df.reset_index()



