import subprocess
import os
from pathlib import Path

# Pipeline Execution Path Initialization
BASE_DIR = os.path.dirname(__file__)

# Stochastic Replication Loop (Seeds 1 to 30)
# Iterates through 30 distinct seeds to fulfill rigorous out-of-sample stability checking
for seed in range(1, 31):
    
    # -------------------------------------------------------------
    # Target Script Assignment Configuration
    # Replace the empty string below with the desired target script filename from Table 1.
    # Example: "fusion_with_att_cnn_lstm.py" or "fusion_no_att_lstm_lstm.py"
    # -------------------------------------------------------------
    target_script = ""
    
    script_path = os.path.join(BASE_DIR, target_script)
    
    # Subprocess Environment Invocation
    # Dispatches synchronous python runtimes passing the current seed as a command-line flag
    subprocess.run(["python", script_path, str(seed)])