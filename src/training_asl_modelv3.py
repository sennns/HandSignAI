import numpy as np
import json
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import pandas as pd

# =========================
# PATH DATASET & OUTPUT
# =========================
DATA_PATH = "asl_landmarks_dataset_v2.npz"  # hasil ekstraksi
MODEL_PATH = "asl_landmarks_mlp_v3.h5"  # Model dengan versi v1
LABEL_MAP_PATH = "asl_label_map_v1.json"  # Label map dengan versi v1
HISTORY_PATH = "training_history_v2.json"  # History dengan versi v1

# =========================
# LOAD DATASET
# =========================
print("[INFO] Loading dataset:", DATA_PATH)
data = np.load(DATA_PATH, allow_pickle=True)

X = data["X"].astype("float32")  # shape (N, 63)
y_chars = data["y"]

print("[INFO] Total samples:", X.shape[0])

# =========================
# BUAT LABEL MAP CHAR → INDEX
# =========================
classes = sorted(list(set(y_chars)))
char_to_idx = {ch: i for i, ch in enumerate(classes)}
idx_to_char = {i: ch for ch, i in char_to_idx.items()}
num_classes = len(classes)

print("[INFO] Detected classes:", classes)
print("[INFO] Total classes:", num_classes)

# ubah huruf ke index
y_idx = np.array([char_to_idx[ch] for ch in y_chars], dtype="int32")

# one-hot encoding
y_cat = tf.keras.utils.to_categorical(y_idx, num_classes=num_classes)

# =========================
# SPLIT TRAIN / VAL
# =========================
X_train, X_val, y_train, y_val = train_test_split(
    X, y_cat,
    test_size=0.2,
    random_state=42
)

print("[INFO] Train samples:", X_train.shape[0])
print("[INFO] Val samples:", X_val.shape[0])

# =========================
# BANGUN MLP MODEL
# =========================
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(63,)),
    tf.keras.layers.Dense(256, activation="relu"), # ReLU digunakan untuk memperkenalkan non-linearitas dalam jaringan, yang memungkinkan jaringan untuk belajar pola yang kompleks dan menghindari masalah vanishing gradient.
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(num_classes, activation="softmax")  
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =========================
# CALLBACK OPTIMASI
# =========================
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ModelCheckpoint(
        MODEL_PATH,
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    )
]

# =========================
# TRAINING
# =========================
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=64,
    callbacks=callbacks,
    verbose=1
)

# =========================
# SIMPAN MODEL & LABEL MAP
# =========================
with open(LABEL_MAP_PATH, "w") as f:
    json.dump({"char_to_idx": char_to_idx}, f, indent=4)

# Simpan history ke file
with open(HISTORY_PATH, "w") as f:
    json.dump(history.history, f)

print("\n[INFO] Training complete.")
print(f"[INFO] Best model saved at: {MODEL_PATH}")
print(f"[INFO] Label map saved at: {LABEL_MAP_PATH}")
print(f"[INFO] History saved at: {HISTORY_PATH}")

# =========================
# EVALUASI MODEL PADA DATA VALIDASI
# =========================
print("\n[INFO] Evaluating model on validation set...")
y_pred_proba = model.predict(X_val)
y_pred = np.argmax(y_pred_proba, axis=1)
y_true = np.argmax(y_val, axis=1)

# Hitung akurasi
val_accuracy = np.mean(y_pred == y_true)
print(f"[INFO] Validation Accuracy: {val_accuracy*100:.2f}%")

# =========================
# 1. TABEL RINGKASAN TRAINING
# =========================
print("\n" + "="*60)
print("TRAINING SUMMARY TABLE")
print("="*60)

# Ambil metrics terakhir
final_train_acc = history.history['accuracy'][-1]
final_val_acc = history.history['val_accuracy'][-1]
final_train_loss = history.history['loss'][-1]
final_val_loss = history.history['val_loss'][-1]

# Ambil metrics terbaik
best_train_acc = max(history.history['accuracy'])
best_val_acc = max(history.history['val_accuracy'])
best_train_loss = min(history.history['loss'])
best_val_loss = min(history.history['val_loss'])

summary_data = {
    'Metric': [
        'Total Epochs',
        'Final Train Accuracy',
        'Final Val Accuracy',
        'Final Train Loss',
        'Final Val Loss',
        'Best Train Accuracy',
        'Best Val Accuracy',
        'Best Train Loss',
        'Best Val Loss',
        'Overfitting Gap (Acc)',
        'Total Parameters'
    ],
    'Value': [
        len(history.history['accuracy']),
        f"{final_train_acc*100:.2f}%",
        f"{final_val_acc*100:.2f}%",
        f"{final_train_loss:.4f}",
        f"{final_val_loss:.4f}",
        f"{best_train_acc*100:.2f}%",
        f"{best_val_acc*100:.2f}%",
        f"{best_train_loss:.4f}",
        f"{best_val_loss:.4f}",
        f"{(final_train_acc - final_val_acc)*100:.2f}%",
        f"{model.count_params():,}"
    ]
}

summary_df = pd.DataFrame(summary_data)
print(summary_df.to_string(index=False))
print("="*60 + "\n")

# Simpan tabel ke CSV
summary_df.to_csv("training_summary.csv", index=False)
print("[INFO] Training summary saved to: training_summary.csv")

# =========================
# 2. CLASSIFICATION REPORT (PER CLASS)
# =========================
print("\n" + "="*60)
print("CLASSIFICATION REPORT (Per Class Performance)")
print("="*60)

# Konversi y_true dan y_pred ke label huruf
y_true_chars = [idx_to_char[i] for i in y_true]
y_pred_chars = [idx_to_char[i] for i in y_pred]

# Generate classification report
class_report = classification_report(
    y_true_chars, 
    y_pred_chars, 
    output_dict=True,
    zero_division=0
)

# Konversi ke DataFrame
class_report_df = pd.DataFrame(class_report).transpose()
print(class_report_df.to_string())
print("="*60 + "\n")

# Simpan classification report
class_report_df.to_csv("classification_report.csv")
print("[INFO] Classification report saved to: classification_report.csv")

# =========================
# 3. TABEL EPOCH-BY-EPOCH METRICS
# =========================
print("\n[INFO] Creating epoch-by-epoch metrics table...")

epochs_data = {
    'Epoch': list(range(1, len(history.history['accuracy']) + 1)),
    'Train Acc': [f"{acc*100:.2f}%" for acc in history.history['accuracy']],
    'Val Acc': [f"{acc*100:.2f}%" for acc in history.history['val_accuracy']],
    'Train Loss': [f"{loss:.4f}" for loss in history.history['loss']],
    'Val Loss': [f"{loss:.4f}" for loss in history.history['val_loss']]
}

epochs_df = pd.DataFrame(epochs_data)
epochs_df.to_csv("epoch_metrics.csv", index=False)
print("[INFO] Epoch metrics saved to: epoch_metrics.csv")

# Tampilkan 10 epoch pertama dan terakhir
print("\n" + "="*60)
print("FIRST 10 EPOCHS:")
print("="*60)
print(epochs_df.head(10).to_string(index=False))

print("\n" + "="*60)
print("LAST 10 EPOCHS:")
print("="*60)
print(epochs_df.tail(10).to_string(index=False))
print("="*60 + "\n")

# =========================
# VISUALISASI LENGKAP
# =========================
print("[INFO] Generating comprehensive visualizations...")

# Create figure with multiple subplots
fig = plt.figure(figsize=(20, 12))

# =========================
# 1. GRAFIK ACCURACY
# =========================
plt.subplot(2, 3, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
plt.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
plt.title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
plt.xlabel('Epochs', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.legend(loc='lower right')
plt.grid(True, alpha=0.3)

# =========================
# 2. GRAFIK LOSS
# =========================
plt.subplot(2, 3, 2)
plt.plot(history.history['loss'], label='Training Loss', linewidth=2)
plt.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
plt.title('Training and Validation Loss', fontsize=14, fontweight='bold')
plt.xlabel('Epochs', fontsize=12)
plt.ylabel('Loss', fontsize=12)
plt.legend(loc='upper right')
plt.grid(True, alpha=0.3)

# =========================
# 3. CONFUSION MATRIX
# =========================
plt.subplot(2, 3, 3)
cm = confusion_matrix(y_true_chars, y_pred_chars, labels=classes)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=classes, yticklabels=classes,
            cbar_kws={'label': 'Count'})
plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('True Label', fontsize=12)

# =========================
# 4. PER-CLASS ACCURACY BAR CHART
# =========================
plt.subplot(2, 3, 4)
per_class_acc = []
for cls in classes:
    mask = np.array(y_true_chars) == cls
    if mask.sum() > 0:
        acc = (np.array(y_pred_chars)[mask] == cls).mean()
        per_class_acc.append(acc * 100)
    else:
        per_class_acc.append(0)

colors = ['green' if acc >= 95 else 'orange' if acc >= 90 else 'red' for acc in per_class_acc]
plt.bar(classes, per_class_acc, color=colors, alpha=0.7)
plt.axhline(y=95, color='r', linestyle='--', label='95% threshold', alpha=0.5)
plt.title('Per-Class Accuracy', fontsize=14, fontweight='bold')
plt.xlabel('Class', fontsize=12)
plt.ylabel('Accuracy (%)', fontsize=12)
plt.xticks(rotation=45)
plt.legend()
plt.grid(True, alpha=0.3, axis='y')

# =========================
# 5. LEARNING RATE vs ACCURACY
# =========================
plt.subplot(2, 3, 5)
epochs = range(1, len(history.history['accuracy']) + 1)
plt.scatter(epochs, history.history['accuracy'], alpha=0.5, label='Train', s=30)
plt.scatter(epochs, history.history['val_accuracy'], alpha=0.5, label='Val', s=30)
plt.title('Accuracy Progress Over Epochs', fontsize=14, fontweight='bold')
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)

# =========================
# 6. METRICS SUMMARY TABLE (as image)
# =========================
plt.subplot(2, 3, 6)
plt.axis('off')

# Create summary text
summary_text = f"""
FINAL METRICS SUMMARY

Training Accuracy:     {final_train_acc*100:.2f}%
Validation Accuracy:   {final_val_acc*100:.2f}%
Training Loss:         {final_train_loss:.4f}
Validation Loss:       {final_val_loss:.4f}

Overfitting Gap:       {(final_train_acc - final_val_acc)*100:.2f}%
Total Epochs:          {len(history.history['accuracy'])}
Total Parameters:      {model.count_params():,}

Best Val Accuracy:     {best_val_acc*100:.2f}%
Best Val Loss:         {best_val_loss:.4f}
"""

plt.text(0.1, 0.5, summary_text, fontsize=12, family='monospace',
         verticalalignment='center',
         bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
plt.title('Training Summary', fontsize=14, fontweight='bold')

# =========================
# SAVE COMPREHENSIVE FIGURE
# =========================
plt.tight_layout()
plt.savefig('training_comprehensive_results.png', dpi=300, bbox_inches='tight')
print("[INFO] Comprehensive visualization saved to: training_comprehensive_results.png")
plt.show()

# =========================
# TAMBAHAN: CONFUSION MATRIX DETAIL
# =========================
print("\n[INFO] Generating detailed confusion matrix...")
plt.figure(figsize=(12, 10))
cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='RdYlGn', 
            xticklabels=classes, yticklabels=classes,
            vmin=0, vmax=1, cbar_kws={'label': 'Accuracy'})
plt.title('Normalized Confusion Matrix (Per-Class Accuracy)', fontsize=16, fontweight='bold')
plt.xlabel('Predicted Label', fontsize=14)
plt.ylabel('True Label', fontsize=14)
plt.tight_layout()
plt.savefig('confusion_matrix_normalized.png', dpi=300, bbox_inches='tight')
print("[INFO] Normalized confusion matrix saved to: confusion_matrix_normalized.png")
plt.show()

# =========================
# PRINT MISCLASSIFIED SAMPLES
# =========================
print("\n" + "="*60)
print("MISCLASSIFIED SAMPLES ANALYSIS")
print("="*60)

misclassified_mask = y_pred != y_true
misclassified_count = misclassified_mask.sum()

print(f"Total Misclassified: {misclassified_count} out of {len(y_true)} ({misclassified_count/len(y_true)*100:.2f}%)")

if misclassified_count > 0:
    print("\nMost Common Misclassifications:")
    misclass_pairs = []
    for true_label, pred_label in zip(y_true[misclassified_mask], y_pred[misclassified_mask]):
        misclass_pairs.append(f"{idx_to_char[true_label]} → {idx_to_char[pred_label]}")
    
    from collections import Counter
    misclass_counter = Counter(misclass_pairs)
    
    for pair, count in misclass_counter.most_common(10):
        print(f"  {pair}: {count} times")

print("="*60)

print("\n[INFO] All training results, tables, and visualizations have been generated!")
print("[INFO] Files created:")
print("  - training_summary.csv")
print("  - classification_report.csv")
print("  - epoch_metrics.csv")
print("  - training_comprehensive_results.png")
print("  - confusion_matrix_normalized.png")