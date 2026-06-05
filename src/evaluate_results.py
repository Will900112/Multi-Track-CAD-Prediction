import os
import pandas as pd
import numpy as np
from pathlib import Path

# Path Resolution
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_RESULT_DIR   = _PROJECT_ROOT / "results"

# Performance Evaluation Directory Configuration
folder_path = str(_RESULT_DIR)

# Baseline Unimodal (Single-Branch) Performance Source Matrices
single_branch_files = [
    "ccs_only_cnn.csv",
    "ccs_only_lstm.csv",
    "drug_only_cnn.csv",
    "drug_only_lstm.csv",
    "lab_only_cnn.csv",
    "lab_only_lstm.csv"
]

# Multimodal Deep Fusion (Table 1) Performance Source Matrices
final_fusion_files = [
    "lab_drug_ccs_cnn.csv",
    "lab_drug_ccs_cnn_attn.csv",
    "lab_drug_ccs_lstm.csv",
    "lab_drug_ccs_lstm_attn.csv",
    "lab_drug_cnn_ccs_lstm.csv",
    "lab_drug_cnn_ccs_lstm_attn.csv",
    "lab_drug_lstm_ccs_cnn.csv",
    "lab_drug_lstm_ccs_cnn_attn.csv"
]

def generate_performance_summary(file_list, output_name):
    """
    Aggregates multi-seed empirical validation outcomes via structural statistical pooling.
    - Computes unbiased sample mean and standard deviation for tracking discrimination metrics (AUC).
    """
    results = []
    for file in file_list:
        file_path = os.path.join(folder_path, file)
        
        # Guard clause to handle instances where incomplete seed training occurs
        if not os.path.exists(file_path):
            print(f"[Warning] Targeted metrics archive missing: {file_path}")
            continue
            
        df = pd.read_csv(file_path, encoding="utf-8-sig")

        # Compute precision descriptive metrics (Unbiased Sample Statistics)
        auc_mean = df["AUC"].mean()
        auc_std = df["AUC"].std(ddof=1)

        results.append({
            "Model Architecture": file.replace(".csv", ""),
            "AUC Mean": round(auc_mean, 3),
            "AUC Std (ddof=1)": round(auc_std, 4)
        })

    # Export statistical pooling outcomes into structural reports
    if results:
        summary_df = pd.DataFrame(results)
        output_path = os.path.join(folder_path, output_name)
        summary_df.to_csv(output_path, index=False, encoding="utf-8-sig")
        print(f"Empirical results successfully synthesized at: {output_path}")

# Execute Empirical Summary Synthesis
# Generate standalone overview matrices for both single-branch baselines and multimodal architectures
generate_performance_summary(single_branch_files, "single_branch_result.csv")
generate_performance_summary(final_fusion_files, "Final_result.csv")