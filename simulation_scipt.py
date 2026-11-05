# SIMULATION DATA FOR ALL 4 CASES =================================================================================================
#   Case 1: no imbalance, no overlap   (balanced,   highly separable)
#   Case 2: no imbalance, yes overlap  (balanced,   overlapping)
#   Case 3: yes imbalance, no overlap  (imbalanced, highly separable)
#   Case 4: yes imbalance, yes overlap (imbalanced, overlapping)

import numpy as np
import pandas as pd
from math import ceil, log2 # to compute a minimum number of informative features
from sklearn.datasets import make_classification # to generate classification datasets
from pathlib import Path # handles file/folder paths in an OS-independent way
from itertools import product


N_REPLICATIONS = 50
RANDOM_STATES = range(1, N_REPLICATIONS + 1)

IMBALANCE_VALUES = [0.01, 0.05, 0.1, 0.15, 0.2]
OVERLAP_VALUES = [0.01, 0.05, 0.1, 0.15, 0.2]
FEATURE_VALUES = [2, 5, 10]

# Folder containing this Python script:
PROJECT_DIR = Path(__file__).resolve().parent # where this script lives 

# Output folders created inside test_scripts
OUTPUT_DIR = PROJECT_DIR / "simulation_datasets" # output gets written under a subfolder next to parent (created if it doesnt exist)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------------------------
# Shared dataset_id schedule (n_samples / n_features / n_clusters) used
# by every case. Only class_sep (overlap) and minority_proportion
# (imbalance) change between cases.
# -------------------------------------------------------------------
BASE_DATASETS = [
    {"dataset_id": 1, "n_samples": 5000, "n_clusters": 1}, 
    {"dataset_id": 2, "n_samples": 6250, "n_clusters": 1}, 
    {"dataset_id": 3, "n_samples": 7500, "n_clusters": 1}, 
    {"dataset_id": 4, "n_samples": 8750, "n_clusters": 1}, 
    {"dataset_id": 5, "n_samples": 10000, "n_clusters": 1}, 
]

# class_sep: 3.0 = highly separable (no overlap)
# minority_proportion: 0.50 = balanced (no imbalance), 0.20 = imbalanced (80/20)
CASES = {
    "case_1": {
        "label": "Case 1: no imbalance, no overlap",
        "class_sep": [3.0], 
        "minority_proportion": [0.50], 

    },
    "case_2": {
        "label": "Case 2: no imbalance, yes overlap",
        "class_sep": OVERLAP_VALUES,
        "minority_proportion": [0.50],
    },
    "case_3": {
        "label": "Case 3: yes imbalance, no overlap",
        "class_sep": [3.0],
        "minority_proportion": IMBALANCE_VALUES
    },
    "case_4": {
        "label": "Case 4: yes imbalance, yes overlap",
        "class_sep": OVERLAP_VALUES,
        "minority_proportion": IMBALANCE_VALUES
    },
}


def build_case_profile(case_settings):
    """
    Combines the shared BASE_DATASETS with a case's class_sep and
    minority_proportion sweep values (cartesian product) to produce
    that case's full dataset_id profile.
    """
    profile = []

    sep_values = case_settings["class_sep"]
    prop_values = case_settings["minority_proportion"]
    
    for row in BASE_DATASETS:
        for sep, prop, nf in product(sep_values, prop_values, FEATURE_VALUES):
            profile.append({
                **row,
                "class_sep": sep,
                "minority_proportion": prop,
                "n_features": nf
            })

    return profile


def generate_dataset(config, random_state):
    """
    Generates one binary classification dataset for the given config/seed.
    """

    n_features = config["n_features"]
    n_clusters = config["n_clusters"]
    minority_proportion = config["minority_proportion"]

    min_informative = ceil(log2(2 * n_clusters))

    n_informative = max(min_informative, round(n_features * 0.60))  # 60% informative variables
    n_redundant = round(n_features * 0.20)  # 20% redundant variables

    # ensure informative + redundant does not exceed total features
    if n_informative + n_redundant > n_features:
        n_redundant = n_features - n_informative

    X, y = make_classification(
        n_samples=config["n_samples"],
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=n_redundant,
        n_repeated=0, # no duplicate columns
        n_classes=2, # binary classification
        n_clusters_per_class=n_clusters,
        weights=[1 - minority_proportion, minority_proportion], # sets the proportions of maj/min class
        class_sep=config["class_sep"],
        flip_y=0.0, # no label noise 
        random_state=random_state,
        shuffle=True # shuffles feature colums (mixes informative & redundant columns)
    )

    return X, y, n_informative, n_redundant



design_rows = []

for case_key, case_settings in CASES.items():

    case_profile = build_case_profile(case_settings)

    dataset_dir = OUTPUT_DIR / case_key / "datasets"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    for config in case_profile:
        for seed in RANDOM_STATES:

            dataset_id = config["dataset_id"]

            experiment_id = (
                f"{case_key}"
                f"_dataset_{dataset_id}"
                f"_sep_{str(config['class_sep']).replace('.', 'p')}"
                f"_prop_{str(config['minority_proportion']).replace('.', 'p')}"
                f"_nf_{config['n_features']}"
                f"_seed_{seed}"
)

            X, y, n_informative, n_redundant = generate_dataset(
                config=config,
                random_state=seed
            )

            dataset_df = pd.DataFrame(
                X,
                columns=[f"X{i}" for i in range(X.shape[1])]
            )

            dataset_df["label"] = y

            output_file = dataset_dir / f"{experiment_id}.csv"
            dataset_df.to_csv(output_file, index=False)

            class_counts = np.bincount(y, minlength=2)

            design_rows.append({
                "experiment_id": experiment_id,
                "case": case_settings["label"],
                "dataset_id": dataset_id,
                "replication": seed,
                "random_state": seed,

                "n_samples": config["n_samples"],
                "n_features": config["n_features"],
                "n_informative": n_informative,
                "n_redundant": n_redundant,
                "n_clusters_per_class": config["n_clusters"],

                "minority_proportion_requested": config["minority_proportion"],
                "class_separation": config["class_sep"],

                "class_0_count": class_counts[0],
                "class_1_count": class_counts[1],
                "dataset_file": str(output_file)
            })

# SAVE DESIGN TABLE (all 4 cases combined)
design_df = pd.DataFrame(design_rows)

design_csv = OUTPUT_DIR / "full_test_design.csv"
design_df.to_csv(design_csv, index=False)

print(f"Total test datasets generated: {len(design_df)}")
print("\nDatasets per case:")
print(design_df.groupby('case').size())

print("\nDatasets per case x dataset_id:")
print(design_df.groupby(['case', 'dataset_id']).size())

print("\nFirst five records:")
print(design_df.head())