
import networkx as nx 
import pandas as pd
import numpy as np




def build_network_and_rank(streamer_data_full, neighbor_map, streamtime_lookup, streamer_games, alpha=1000):
    """
    Adds a universal node, builds an edge list, constructs a directed graph,
    and computes PageRank scores for all streamers.

    Parameters:
        streamer_data_full : pd.DataFrame - the full merged streamer dataset
        neighbor_map       : dict - maps each streamer to their list of neighbors
        streamtime_lookup  : dict - maps each streamer to their total stream time
        streamer_games     : dict - maps each streamer to their set of games
        alpha              : float - configurable stream time for the universal node

    Returns:
        streamer_data_full : pd.DataFrame - dataset with universal node appended
        edge_list          : pd.DataFrame - directed weighted edge list
        pagerank_df        : pd.DataFrame - PageRank scores indexed by channel_name
    """
    # ----------------------
    # Universal Node Addition
    # ----------------------
    universal_name = "__universal_node__"
    all_games = list({g for games in streamer_games.values() for g in games})
    all_streamers = list(streamer_games.keys())

    universal_rows = pd.DataFrame({
        "channel_name": universal_name,
        "game": all_games,
        "stream_time": alpha / len(all_games)
    })

    universal_rows["neighbors"] = [all_streamers] * len(universal_rows)
    universal_rows["outside_streamtime"] = sum(streamtime_lookup.values())
    universal_rows["total_streamtime"] = alpha

    neighbor_map[universal_name] = all_streamers
    for streamer in all_streamers:
        neighbor_map[streamer].append(universal_name)

    # Update streamtime_lookup to include universal node
    streamtime_lookup[universal_name] = alpha

    # Compute outside_streamtime for universal node
    neighbor_streamtime = {
        streamer: sum(streamtime_lookup[n] for n in neighbors)
        for streamer, neighbors in neighbor_map.items()
    }

    streamer_data_full = pd.concat([streamer_data_full, universal_rows], ignore_index=True)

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

    # ----------------------
    # Markov Chain / PageRank
    # ----------------------
    G = nx.from_pandas_edgelist(
        edge_list,
        source="source",
        target="target",
        edge_attr="weight",
        create_using=nx.DiGraph()
    )

    page_rank_results = nx.pagerank(G)
    pagerank_df = pd.DataFrame.from_dict(
        page_rank_results,
        orient="index",
        columns=["pagerank"]
    )
    pagerank_df.index.name = "channel_name"

    return streamer_data_full, edge_list, pagerank_df
