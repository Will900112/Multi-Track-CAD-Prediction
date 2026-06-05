import numpy as np
import pandas as pd
import gc, os, sys, tensorflow as tf
from tensorflow.keras.layers import Input, Reshape, Conv2D, Dense, Flatten
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, LearningRateScheduler
from tensorflow.keras.metrics import AUC
from tensorflow.keras import backend as K
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import train_test_split
from pathlib import Path

# Dynamic Argument Execution Entry
# Retrieve seed identifier via command line interface to enable multi-seed pipeline execution
seed = int(sys.argv[1])
# Path Resolution (relative to project root: src/../ = project root)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DATA_DIR     = _PROJECT_ROOT / "data"
_NPZ_DIR      = _DATA_DIR / "npz_per_seed"
_RESULT_DIR   = _PROJECT_ROOT / "results"


# Multi-Branch Repository Ingestion
npz_file = str(_NPZ_DIR / f"seed{seed}.npz")
data = np.load(npz_file, allow_pickle=True)
X_drug, y, ID_array = data['X_drug'], data['y'], data['ID_array']

# Deterministic Participant Alignment & Data Partitioning
# Re-extract master universe of identifiers to mirror upstream XGBoost resampling conditions
sample_csv = str(_DATA_DIR / "Exposure_quantity_hospital_merged.csv")
all_ids_global = sorted(pd.read_csv(sample_csv, usecols=["ID"], encoding="utf-8-sig")["ID"].unique())

# Split baseline subject pool into 80% training and 20% validation testing sets (Section 4.1)
train_ids, test_ids = train_test_split(all_ids_global, test_size=0.2, random_state=seed)
train_ids_set, test_ids_set = set(train_ids), set(test_ids)

# Map clinical identifiers back to sample dimensions to preserve structural row-wise constraints
train_mask = np.array([id_ in train_ids_set for id_ in ID_array])
test_mask  = np.array([id_ in test_ids_set for id_ in ID_array])

X_drug_train, X_drug_test = X_drug[train_mask], X_drug[test_mask]
y_train, y_test = y[train_mask], y[test_mask]

# Spatial-Temporal 2D-CNN Architecture Implementation
def create_model(drug_dim):
    """
    Formulates a single-branch Clinical Exposure Encoder using deep 2D convolutions.
    - Captures temporal progression across rows (5 steps) and medication patterns across columns (drug_dim).
    """
    input_drug = Input(shape=(5, drug_dim), name='drug_input')
    
    # Project 3D longitudinal feature block into 4D single-channel spatial tensor [Batch, Height, Width, Channel]
    reshaped_drug = Reshape((5, drug_dim, 1))(input_drug)

    # Hierarchical feature extraction utilizing stacked Conv2D operators with uniform padding
    x = Conv2D(128, (3, 3), activation='relu', padding='same')(reshaped_drug)
    x = Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = Conv2D(32, (3, 3), activation='relu', padding='same')(x)
    x = Flatten()(x)

    # Fully-connected classification layers mapped to logistic distribution spaces
    x = Dense(64, activation='relu')(x)
    x = Dense(16, activation='relu')(x)
    output = Dense(1, activation='sigmoid')(x)

    model = Model(inputs=input_drug, outputs=output)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=[AUC(name='auc')])
    return model

# Optimization Scheduling & Prevalence Balancing
def lr_schedule(epoch, lr):
    """
    Executes customized continuous decay optimization scheduling to fine-tune network weights.
    """
    return 0.0005 if epoch == 0 else lr * 0.8

callbacks = [
    LearningRateScheduler(lr_schedule, verbose=1),
    # Prevent overfitting by stopping training when discrimination metrics halt improvements
    EarlyStopping(monitor='val_auc', patience=3, mode='max', restore_best_weights=True)
]

# Compute class-weight balance multipliers to mitigate structural diagnostic case prevalences
class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
cw_dict = {i: w for i, w in enumerate(class_weights)}

# Network Training Optimization Pass
drug_dim = X_drug.shape[2]
model = create_model(drug_dim)

model.fit(
    x=X_drug_train,
    y=y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.2, # Allocate localized holdout subsets for optimization monitoring
    verbose=1,
    callbacks=callbacks,
    class_weight=cw_dict
)

# Out-of-Sample Empirical Evaluation
loss, auc_value = model.evaluate(x=X_drug_test, y=y_test, verbose=0)
print(f"[seed={seed}] => Test Loss={loss:.4f}, AUC={auc_value:.4f}")

# Longitudinal Performance Logging and Storage
out_dir = str(_RESULT_DIR)
os.makedirs(out_dir, exist_ok=True)
csv_path = os.path.join(out_dir, "drug_only_cnn.csv")

if os.path.exists(csv_path):
    res_df = pd.read_csv(csv_path)
else:
    res_df = pd.DataFrame(columns=['seed', 'loss', 'AUC'])

# Append seed-specific validation outcome parameters into cumulative log matrix
res_df = pd.concat([res_df, pd.DataFrame([{'seed': seed, 'loss': loss, 'AUC': auc_value}])], ignore_index=True)
res_df.to_csv(csv_path, index=False, encoding='utf-8-sig')

# Memory Management & Hardware Clean-Up
# De-allocate variables and release Keras graph memory structures to guarantee structural efficiency
del model; K.clear_session(); gc.collect()
