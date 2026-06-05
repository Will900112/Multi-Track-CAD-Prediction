import numpy as np
import pandas as pd
import gc, os, sys, tensorflow as tf
from tensorflow.keras.layers import Input, Conv2D, Reshape, Dense, Flatten, Concatenate, Attention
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
npz_path = str(_NPZ_DIR / f"seed{seed}.npz")
data = np.load(npz_path, allow_pickle=True)
X_ccs, X_lab, X_drug = data['X_ccs'], data['X_lab'], data['X_drug']
y, ID_array = data['y'], data['ID_array']

# Deterministic Participant Alignment & Data Partitioning
# Re-extract master universe of identifiers to mirror upstream XGBoost resampling conditions
sample_df = pd.read_csv(str(_DATA_DIR / "Exposure_quantity_hospital_merged.csv"), encoding="utf-8-sig")
all_ids_global = sorted(sample_df['ID'].unique())

# Split baseline subject pool into 80% training and 20% validation testing sets (Section 4.1)
train_ids, test_ids = train_test_split(all_ids_global, test_size=0.2, random_state=seed)
train_mask = np.array([id_ in set(train_ids) for id_ in ID_array])
test_mask  = np.array([id_ in set(test_ids) for id_ in ID_array])

X_ccs_train, X_ccs_test = X_ccs[train_mask], X_ccs[test_mask]
X_lab_train, X_lab_test = X_lab[train_mask], X_lab[test_mask]
X_drug_train, X_drug_test = X_drug[train_mask], X_drug[test_mask]
y_train, y_test = y[train_mask], y[test_mask]

# Homogeneous CNN Architecture with Bidirectional Cross-Attention
def create_model(ccs_dim, lab_dim, drug_dim):
    """
    Formulates a multi-branch network leveraging 2D convolutions paired with cross-attention.
    - Captures inter-modality semantic dependencies by mapping co-occurring clinical contexts.
    """
    # Branch A: Diagnostic Profile Encoder Core (CCS Sub-network)
    input_ccs = Input(shape=(5, ccs_dim), name='ccs_input')
    reshaped_ccs = Reshape((5, ccs_dim, 1))(input_ccs)
    x1 = Conv2D(128, (3, 3), activation='relu', padding='same')(reshaped_ccs)
    x1 = Conv2D(64, (3, 3), activation='relu', padding='same')(x1)
    x1 = Conv2D(32, (3, 3), activation='relu', padding='same')(x1)
    x1 = Flatten()(x1)
    x1_dense = Dense(128, activation='relu')(x1)

    # Input layers for Physiological Measures and Clinical Exposure paths
    input_lab = Input(shape=(5, lab_dim), name='lab_input')
    input_drug = Input(shape=(5, drug_dim), name='drug_input')

    # Branch B & C: Combined Physiological-Exposure Convolutional Tier
    # Concatenate medication and laboratory tracking matrices along the feature dimension space
    merged_input = Concatenate(axis=-1)([input_lab, input_drug])
    reshaped_input = Reshape((5, lab_dim + drug_dim, 1))(merged_input)

    # Extract high-level abstract interactions using deep spatial-temporal 2D convolutions
    x2 = Conv2D(256, (3, 3), activation='relu', padding='same')(reshaped_input)
    x2 = Conv2D(128, (3, 3), activation='relu', padding='same')(x2)
    x2 = Conv2D(64, (3, 3), activation='relu', padding='same')(x2)
    x2 = Conv2D(32, (3, 3), activation='relu', padding='same')(x2)
    x2 = Flatten()(x2)
    x2_dense = Dense(128, activation='relu')(x2)

    # Bidirectional Cross-Attention Interleaving Core
    # Transform dense latent feature shapes to fit query-key-value tensor tracking conditions
    q1 = tf.expand_dims(x1_dense, axis=1)
    v1 = tf.expand_dims(x2_dense, axis=1)
    # Query: Diagnostic Profiles attend to Value: Physiological-Exposure contexts
    attention_ccs = Attention()([q1, v1])
    attention_ccs = Flatten()(attention_ccs)

    q2 = tf.expand_dims(x2_dense, axis=1)
    v2 = tf.expand_dims(x1_dense, axis=1)
    # Query: Physiological-Exposure contexts attend to Value: Diagnostic Profiles
    attention_labdrug = Attention()([q2, v2])
    attention_labdrug = Flatten()(attention_labdrug)

    # Multi-Branch Feature Fusion Block (Hybrid Concatenation with Cross-Attention)
    # Concatenate local structural embeddings and reciprocal attentive vectors into a global descriptor
    x_all = Concatenate()([x1_dense, x2_dense, attention_ccs, attention_labdrug])
    x_all = Dense(64, activation='relu')(x_all)
    x_all = Dense(8, activation='relu')(x_all)
    output = Dense(1, activation='sigmoid')(x_all)

    model = Model(inputs=[input_ccs, input_lab, input_drug], outputs=output)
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
ccs_dim, lab_dim, drug_dim = X_ccs.shape[2], X_lab.shape[2], X_drug.shape[2]
model = create_model(ccs_dim, lab_dim, drug_dim)

model.fit(
    x=[X_ccs_train, X_lab_train, X_drug_train],
    y=y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.2, # Allocate localized holdout subsets for optimization monitoring
    verbose=1,
    callbacks=callbacks,
    class_weight=cw_dict
)

# Out-of-Sample Empirical Evaluation
loss, auc_val = model.evaluate([X_ccs_test, X_lab_test, X_drug_test], y_test, verbose=0)
print(f"[seed={seed}]  Test loss={loss:.4f}  AUC={auc_val:.4f}")

# Longitudinal Performance Logging and Storage
out_dir = str(_RESULT_DIR)
os.makedirs(out_dir, exist_ok=True)
csv_path = os.path.join(out_dir, "lab_drug_ccs_cnn_attn.csv")

if os.path.exists(csv_path):
    res_df = pd.read_csv(csv_path)
else:
    res_df = pd.DataFrame(columns=['seed', 'loss', 'AUC'])

# Append seed-specific validation outcome parameters into cumulative log matrix
res_df = pd.concat([res_df, pd.DataFrame([{'seed': seed, 'loss': loss, 'AUC': auc_val}])], ignore_index=True)
res_df.to_csv(csv_path, index=False, encoding='utf-8-sig')

# Memory Management & Hardware Clean-Up
# De-allocate variables and release Keras graph memory structures to guarantee structural efficiency
del model; K.clear_session(); gc.collect()
