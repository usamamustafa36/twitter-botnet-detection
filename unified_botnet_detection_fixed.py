
# Unified Botnet Detection Script
# This script performs all four thesis objectives using synthetic data:
# 1. Multi-platform generalization
# 2. Accuracy and scalability testing
# 3. Model interpretability with SHAP
# 4. Maliciousness scoring and classification

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # Force XGBoost to use CPU
from xgboost import XGBClassifier
import shap
import warnings
import json
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

warnings.filterwarnings("ignore")

# Create main results directory
def create_phase_directories():
    """Create directories for each phase"""
    base_dir = "botnet_detection_results"
    phases = ["phase1_data_generation", "phase2_multiplatform", "phase3_scalability", 
              "phase4_model_training", "phase5_explainability", "phase6_risk_assessment"]
    
    for phase in phases:
        phase_dir = os.path.join(base_dir, phase)
        os.makedirs(phase_dir, exist_ok=True)
        print(f"Created directory: {phase_dir}")
    
    return base_dir

# === Phase 1: Dataset Generation ===
print("\n[1] Phase 1: Dataset Generation")
base_dir = create_phase_directories()
phase1_dir = os.path.join(base_dir, "phase1_data_generation")

np.random.seed(42)
N_SAMPLES = 10000
BOT_RATIO = 0.3
PLATFORMS = ['Twitter', 'Reddit', 'Instagram']
START_DATE = pd.to_datetime("2023-01-01")
END_DATE = pd.to_datetime("2024-01-01")

df = pd.DataFrame(index=range(N_SAMPLES))
df['is_bot'] = np.random.choice([0, 1], size=N_SAMPLES, p=[1 - BOT_RATIO, BOT_RATIO])
df['platform'] = np.random.choice(PLATFORMS, size=N_SAMPLES)
df['timestamp'] = pd.to_datetime(np.random.randint(START_DATE.value // 10**9, END_DATE.value // 10**9, size=N_SAMPLES), unit='s')

df['screen_name_length'] = np.where(df['is_bot'], np.random.normal(8, 2, N_SAMPLES), np.random.normal(12, 3, N_SAMPLES)).clip(5, 20)
df['digits_in_name'] = np.where(df['is_bot'], np.random.binomial(15, 0.4, N_SAMPLES), np.random.binomial(15, 0.1, N_SAMPLES))
df['description_length'] = np.where(df['is_bot'], np.random.poisson(5, N_SAMPLES), np.random.poisson(20, N_SAMPLES))
df['default_image'] = np.where(df['is_bot'], np.random.binomial(1, 0.8, N_SAMPLES), np.random.binomial(1, 0.2, N_SAMPLES))

log_means = {'bot': {'followers': 4.0, 'friends': 7.0}, 'human': {'followers': 6.5, 'friends': 5.5}}
cov = [[1.0, 0.7], [0.7, 1.0]]
for label in [0, 1]:
    mask = df['is_bot'] == label
    key = 'bot' if label else 'human'
    log_vals = np.random.multivariate_normal([log_means[key]['followers'], log_means[key]['friends']], cov, size=mask.sum())
    df.loc[mask, 'followers_count'] = np.exp(log_vals[:, 0])
    df.loc[mask, 'friends_count'] = np.exp(log_vals[:, 1])

df['tweets_per_day'] = np.where(df['is_bot'], np.random.lognormal(3.0, 0.5, N_SAMPLES), np.random.lognormal(1.5, 0.7, N_SAMPLES))
df['inter_tweet_mean'] = np.where(df['is_bot'], 60 / np.random.exponential(0.5, N_SAMPLES), 60 / np.random.exponential(0.1, N_SAMPLES))
df['avg_word_count'] = np.where(df['is_bot'], np.random.poisson(8, N_SAMPLES), np.random.poisson(15, N_SAMPLES))

human_pos = np.random.dirichlet([5, 3, 2, 1, 1, 1, 1, 1, 1], N_SAMPLES)
bot_pos = np.random.dirichlet([1, 1, 5, 3, 2, 1, 1, 1, 10], N_SAMPLES)
for i in range(9):
    df[f'pos_{i}'] = np.where(df['is_bot'], bot_pos[:, i], human_pos[:, i])

df['sentiment_valence'] = np.where(df['is_bot'], np.random.normal(-0.5, 0.3, N_SAMPLES), np.random.normal(0.5, 0.3, N_SAMPLES))
df['emoticon_ratio'] = np.where(df['is_bot'], np.random.beta(1, 5, N_SAMPLES), np.random.beta(3, 3, N_SAMPLES))

from sklearn.preprocessing import MinMaxScaler
X_temp = df.drop(columns=['is_bot', 'platform', 'timestamp'])
X_temp = MinMaxScaler().fit_transform(X_temp)
weights = np.random.randn(X_temp.shape[1])
df['cap_score'] = 1 / (1 + np.exp(-(X_temp @ weights + np.random.randn())))

noise_indices = np.random.choice(df.index, size=int(0.05 * N_SAMPLES), replace=False)
df.loc[noise_indices, 'is_bot'] = 1 - df.loc[noise_indices, 'is_bot']

# Save Phase 1 outputs
df.to_csv(os.path.join(phase1_dir, 'synthetic_dataset.csv'), index=False)
print(f"Dataset saved: {os.path.join(phase1_dir, 'synthetic_dataset.csv')}")

# Create data summary
data_summary = {
    "total_samples": len(df),
    "bot_samples": int(df['is_bot'].sum()),
    "human_samples": int((df['is_bot'] == 0).sum()),
    "bot_ratio": float(df['is_bot'].mean()),
    "platforms": df['platform'].value_counts().to_dict(),
    "features": list(df.columns),
    "generation_timestamp": datetime.now().isoformat()
}

with open(os.path.join(phase1_dir, 'data_summary.json'), 'w') as f:
    json.dump(data_summary, f, indent=2)
print(f"Data summary saved: {os.path.join(phase1_dir, 'data_summary.json')}")

# Create data visualization
plt.figure(figsize=(15, 10))

# Platform distribution
plt.subplot(2, 3, 1)
df['platform'].value_counts().plot(kind='bar')
plt.title('Platform Distribution')
plt.ylabel('Count')

# Bot vs Human distribution
plt.subplot(2, 3, 2)
df['is_bot'].value_counts().plot(kind='bar')
plt.title('Bot vs Human Distribution')
plt.ylabel('Count')

# Feature distributions
plt.subplot(2, 3, 3)
df.groupby('is_bot')['followers_count'].mean().plot(kind='bar')
plt.title('Average Followers by Class')
plt.ylabel('Followers Count')

plt.subplot(2, 3, 4)
df.groupby('is_bot')['tweets_per_day'].mean().plot(kind='bar')
plt.title('Average Tweets per Day by Class')
plt.ylabel('Tweets per Day')

plt.subplot(2, 3, 5)
df.groupby('is_bot')['sentiment_valence'].mean().plot(kind='bar')
plt.title('Average Sentiment by Class')
plt.ylabel('Sentiment Valence')

plt.subplot(2, 3, 6)
df.groupby('is_bot')['screen_name_length'].mean().plot(kind='bar')
plt.title('Average Screen Name Length by Class')
plt.ylabel('Screen Name Length')

plt.tight_layout()
plt.savefig(os.path.join(phase1_dir, 'data_visualization.png'), dpi=300, bbox_inches='tight')
plt.close()
print(f"Data visualization saved: {os.path.join(phase1_dir, 'data_visualization.png')}")

# === Phase 2: Multi-Platform Generalization ===
print("\n[2] Phase 2: Multi-Platform Generalization")
phase2_dir = os.path.join(base_dir, "phase2_multiplatform")

platforms = df["platform"].unique().tolist()
results = {}

for test_platform in platforms:
    train_df = df[df["platform"] != test_platform]
    test_df = df[df["platform"] == test_platform]

    X_train = train_df.drop(columns=["is_bot", "timestamp"])
    y_train = train_df["is_bot"]
    X_test = test_df.drop(columns=["is_bot", "timestamp"])
    y_test = test_df["is_bot"]

    num_feats = X_train.select_dtypes(include=["float64", "int64"]).columns.tolist()
    cat_feats = ["platform"]

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), num_feats),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_feats)
    ])

    model = Pipeline([
        ("prep", preprocessor),
        ("clf", XGBClassifier(use_label_encoder=False, eval_metric="logloss", tree_method='hist'))
    ])

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    from sklearn.metrics import classification_report, accuracy_score, matthews_corrcoef
    report = classification_report(y_test, y_pred, output_dict=True)
    
    # Calculate additional metrics
    accuracy = accuracy_score(y_test, y_pred)
    mcc = matthews_corrcoef(y_test, y_pred)
    
    results[test_platform] = {
        "precision": report["1"]["precision"],
        "recall": report["1"]["recall"],
        "f1-score": report["1"]["f1-score"],
        "accuracy": accuracy,
        "mcc": mcc
    }

# Save Phase 2 results
results_df = pd.DataFrame(results).T
results_df.to_csv(os.path.join(phase2_dir, 'cross_platform_results.csv'))
print(f"Cross-platform results saved: {os.path.join(phase2_dir, 'cross_platform_results.csv')}")

# Save detailed results
with open(os.path.join(phase2_dir, 'cross_platform_detailed.json'), 'w') as f:
    json.dump(results, f, indent=2)
print(f"Detailed results saved: {os.path.join(phase2_dir, 'cross_platform_detailed.json')}")

# Create comprehensive visualizations for Phase 2
print("Creating Phase 2 visualizations...")

# 1. Line chart for all metrics across platforms
plt.figure(figsize=(15, 10))

# Subplot 1: All metrics line chart
plt.subplot(2, 2, 1)
metrics = ['precision', 'recall', 'f1-score', 'accuracy', 'mcc']
colors = ['blue', 'red', 'green', 'orange', 'purple']
markers = ['o', 's', '^', 'D', 'v']

for i, metric in enumerate(metrics):
    values = [results[platform][metric] for platform in platforms]
    plt.plot(platforms, values, marker=markers[i], linewidth=2, markersize=8, 
             label=metric.replace('-', ' ').title(), color=colors[i])

plt.xlabel('Platform', fontsize=12)
plt.ylabel('Score', fontsize=12)
plt.title('Cross-Platform Performance Metrics', fontsize=14, fontweight='bold')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)

# Subplot 2: Bar chart for F1-scores
plt.subplot(2, 2, 2)
f1_scores = [results[platform]['f1-score'] for platform in platforms]
bars = plt.bar(platforms, f1_scores, color=['#FF6B6B', '#4ECDC4', '#45B7D1'], alpha=0.8)
plt.xlabel('Platform', fontsize=12)
plt.ylabel('F1-Score', fontsize=12)
plt.title('F1-Score by Platform', fontsize=14, fontweight='bold')
plt.ylim(0.85, 0.95)
plt.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for bar, score in zip(bars, f1_scores):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005, 
             f'{score:.3f}', ha='center', va='bottom', fontweight='bold')

# Subplot 3: Accuracy comparison
plt.subplot(2, 2, 3)
accuracies = [results[platform]['accuracy'] for platform in platforms]
bars = plt.bar(platforms, accuracies, color=['#96CEB4', '#FFEAA7', '#DDA0DD'], alpha=0.8)
plt.xlabel('Platform', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.title('Accuracy by Platform', fontsize=14, fontweight='bold')
plt.ylim(0.90, 0.98)
plt.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for bar, acc in zip(bars, accuracies):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005, 
             f'{acc:.3f}', ha='center', va='bottom', fontweight='bold')

# Subplot 4: MCC comparison
plt.subplot(2, 2, 4)
mcc_scores = [results[platform]['mcc'] for platform in platforms]
bars = plt.bar(platforms, mcc_scores, color=['#FF8C94', '#87CEEB', '#98FB98'], alpha=0.8)
plt.xlabel('Platform', fontsize=12)
plt.ylabel('MCC Score', fontsize=12)
plt.title('Matthews Correlation Coefficient by Platform', fontsize=14, fontweight='bold')
plt.ylim(0.80, 0.95)
plt.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for bar, mcc in zip(bars, mcc_scores):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005, 
             f'{mcc:.3f}', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(phase2_dir, 'cross_platform_metrics.png'), dpi=300, bbox_inches='tight')
plt.close()
print(f"Cross-platform metrics visualization saved: {os.path.join(phase2_dir, 'cross_platform_metrics.png')}")

# Create individual metric line charts
plt.figure(figsize=(20, 15))

# Individual line charts for each metric
metrics_info = [
    ('precision', 'Precision', 'blue', 'o'),
    ('recall', 'Recall', 'red', 's'),
    ('f1-score', 'F1-Score', 'green', '^'),
    ('accuracy', 'Accuracy', 'orange', 'D'),
    ('mcc', 'MCC', 'purple', 'v')
]

for i, (metric, title, color, marker) in enumerate(metrics_info, 1):
    plt.subplot(3, 2, i)
    values = [results[platform][metric] for platform in platforms]
    
    plt.plot(platforms, values, marker=marker, linewidth=3, markersize=10, 
             color=color, label=title)
    plt.fill_between(platforms, values, alpha=0.2, color=color)
    
    plt.xlabel('Platform', fontsize=12)
    plt.ylabel(title, fontsize=12)
    plt.title(f'{title} Across Platforms', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    
    # Add value annotations
    for j, (platform, value) in enumerate(zip(platforms, values)):
        plt.annotate(f'{value:.3f}', (j, value), textcoords="offset points", 
                    xytext=(0,10), ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(phase2_dir, 'individual_metrics_line_charts.png'), dpi=300, bbox_inches='tight')
plt.close()
print(f"Individual metrics line charts saved: {os.path.join(phase2_dir, 'individual_metrics_line_charts.png')}")

# Create separate JPEG files for each metric
print("Creating separate JPEG files for each metric...")

metrics_info_separate = [
    ('precision', 'Precision', '#1f77b4', 'o', 0.93, 0.96),
    ('recall', 'Recall', '#ff7f0e', 's', 0.86, 0.90),
    ('f1-score', 'F1-Score', '#2ca02c', '^', 0.90, 0.93),
    ('accuracy', 'Accuracy', '#d62728', 'D', 0.94, 0.96),
    ('mcc', 'MCC', '#9467bd', 'v', 0.86, 0.90)
]

for metric, title, color, marker, y_min, y_max in metrics_info_separate:
    # Create individual figure for each metric
    plt.figure(figsize=(12, 8))
    
    values = [results[platform][metric] for platform in platforms]
    
    # Create line plot
    plt.plot(platforms, values, marker=marker, linewidth=4, markersize=12, 
             color=color, label=title, alpha=0.8)
    
    # Add fill area
    plt.fill_between(platforms, values, alpha=0.3, color=color)
    
    # Customize the plot
    plt.xlabel('Social Media Platform', fontsize=14, fontweight='bold')
    plt.ylabel(f'{title} Score', fontsize=14, fontweight='bold')
    plt.title(f'{title} Performance Across Social Media Platforms\nBotnet Detection Model', 
              fontsize=16, fontweight='bold', pad=20)
    
    # Set y-axis limits for better visualization
    plt.ylim(y_min, y_max)
    
    # Add grid
    plt.grid(True, alpha=0.3, linestyle='--')
    
    # Rotate x-axis labels
    plt.xticks(rotation=45, fontsize=12)
    plt.yticks(fontsize=12)
    
    # Add value annotations on data points
    for i, (platform, value) in enumerate(zip(platforms, values)):
        plt.annotate(f'{value:.3f}', 
                    xy=(i, value), 
                    xytext=(0, 15),
                    textcoords='offset points',
                    ha='center',
                    va='bottom',
                    fontsize=12,
                    fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor=color))
    
    # Add legend
    plt.legend(loc='upper right', fontsize=12)
    
    # Add performance insights as text
    best_platform = max(results.keys(), key=lambda x: results[x][metric])
    best_value = results[best_platform][metric]
    worst_platform = min(results.keys(), key=lambda x: results[x][metric])
    worst_value = results[worst_platform][metric]
    
    insight_text = f"Best: {best_platform} ({best_value:.3f})\nWorst: {worst_platform} ({worst_value:.3f})"
    plt.text(0.02, 0.98, insight_text, transform=plt.gca().transAxes, 
             fontsize=11, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    
    # Tight layout and save
    plt.tight_layout()
    
    # Save as JPEG
    jpeg_filename = f'{metric}_performance.jpeg'
    plt.savefig(os.path.join(phase2_dir, jpeg_filename), 
                dpi=300, bbox_inches='tight', format='jpeg')
    plt.close()
    
    print(f"Individual {title} chart saved: {os.path.join(phase2_dir, jpeg_filename)}")

# Create separate bar charts for each metric as well
print("Creating separate bar charts for each metric...")

for metric, title, color, marker, y_min, y_max in metrics_info_separate:
    # Create individual bar chart for each metric
    plt.figure(figsize=(10, 8))
    
    values = [results[platform][metric] for platform in platforms]
    
    # Create bar plot
    bars = plt.bar(platforms, values, color=color, alpha=0.7, edgecolor='black', linewidth=2)
    
    # Customize the plot
    plt.xlabel('Social Media Platform', fontsize=14, fontweight='bold')
    plt.ylabel(f'{title} Score', fontsize=14, fontweight='bold')
    plt.title(f'{title} Performance Comparison\nBotnet Detection Model', 
              fontsize=16, fontweight='bold', pad=20)
    
    # Set y-axis limits
    plt.ylim(y_min, y_max)
    
    # Add grid
    plt.grid(True, alpha=0.3, axis='y', linestyle='--')
    
    # Rotate x-axis labels
    plt.xticks(rotation=45, fontsize=12)
    plt.yticks(fontsize=12)
    
    # Add value labels on bars
    for bar, value in zip(bars, values):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                f'{value:.3f}', ha='center', va='bottom', 
                fontsize=12, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9))
    
    # Add performance ranking
    sorted_platforms = sorted(results.keys(), key=lambda x: results[x][metric], reverse=True)
    ranking_text = "Ranking:\n" + "\n".join([f"{i+1}. {platform} ({results[platform][metric]:.3f})" 
                                            for i, platform in enumerate(sorted_platforms)])
    
    plt.text(0.02, 0.98, ranking_text, transform=plt.gca().transAxes, 
             fontsize=11, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    # Tight layout and save
    plt.tight_layout()
    
    # Save as JPEG
    bar_jpeg_filename = f'{metric}_bar_chart.jpeg'
    plt.savefig(os.path.join(phase2_dir, bar_jpeg_filename), 
                dpi=300, bbox_inches='tight', format='jpeg')
    plt.close()
    
    print(f"Individual {title} bar chart saved: {os.path.join(phase2_dir, bar_jpeg_filename)}")

# Create performance summary table visualization
fig, ax = plt.subplots(figsize=(12, 8))
ax.axis('tight')
ax.axis('off')

# Prepare data for table
table_data = []
for platform in platforms:
    row = [platform]
    for metric in metrics:
        row.append(f"{results[platform][metric]:.3f}")
    table_data.append(row)

# Create table
table = ax.table(cellText=table_data,
                colLabels=['Platform'] + [m.replace('-', ' ').title() for m in metrics],
                cellLoc='center',
                loc='center',
                colWidths=[0.2] + [0.16] * len(metrics))

# Style the table
table.auto_set_font_size(False)
table.set_fontsize(12)
table.scale(1.2, 1.5)

# Color header
for i in range(len(metrics) + 1):
    table[(0, i)].set_facecolor('#4CAF50')
    table[(0, i)].set_text_props(weight='bold', color='white')

# Color alternate rows
for i in range(1, len(platforms) + 1):
    for j in range(len(metrics) + 1):
        if i % 2 == 0:
            table[(i, j)].set_facecolor('#f0f0f0')

plt.title('Cross-Platform Performance Summary', fontsize=16, fontweight='bold', pad=20)
plt.savefig(os.path.join(phase2_dir, 'performance_summary_table.png'), dpi=300, bbox_inches='tight')
plt.close()
print(f"Performance summary table saved: {os.path.join(phase2_dir, 'performance_summary_table.png')}")

print(results_df)

# === Phase 3: Accuracy and Scalability ===
print("\n[3] Phase 3: Accuracy and Scalability Testing")
phase3_dir = os.path.join(base_dir, "phase3_scalability")

X_all = df.drop(columns=["is_bot", "timestamp"])
y_all = df["is_bot"]
sample_sizes = [1000, 5000, 10000]
num_feats = X_all.select_dtypes(include=["float64", "int64"]).columns.tolist()
cat_feats = ["platform"]

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_feats),
    ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_feats)
])

scalability_results = {}
for size in sample_sizes:
    X_sample = X_all.iloc[:size]
    y_sample = y_all.iloc[:size]
    pipeline = Pipeline([
        ("prep", preprocessor),
        ("clf", XGBClassifier(use_label_encoder=False, eval_metric="logloss", tree_method='hist'))
    ])
    scores = cross_val_score(pipeline, X_sample, y_sample, cv=5, scoring="accuracy")
    mean_score = np.mean(scores)
    std_score = np.std(scores)
    scalability_results[size] = {
        "mean_accuracy": float(mean_score),
        "std_accuracy": float(std_score),
        "scores": scores.tolist()
    }
    print(f"Sample Size: {size} | Accuracy: {mean_score:.4f} ± {std_score:.4f}")

# Save Phase 3 results
with open(os.path.join(phase3_dir, 'scalability_results.json'), 'w') as f:
    json.dump(scalability_results, f, indent=2)
print(f"Scalability results saved: {os.path.join(phase3_dir, 'scalability_results.json')}")

# Create scalability visualization
sizes = list(scalability_results.keys())
accuracies = [scalability_results[size]['mean_accuracy'] for size in sizes]
stds = [scalability_results[size]['std_accuracy'] for size in sizes]

plt.figure(figsize=(10, 6))
plt.errorbar(sizes, accuracies, yerr=stds, marker='o', capsize=5, capthick=2)
plt.xlabel('Sample Size')
plt.ylabel('Cross-Validation Accuracy')
plt.title('Model Accuracy vs Sample Size')
plt.grid(True, alpha=0.3)
plt.savefig(os.path.join(phase3_dir, 'scalability_plot.png'), dpi=300, bbox_inches='tight')
plt.close()
print(f"Scalability plot saved: {os.path.join(phase3_dir, 'scalability_plot.png')}")

# === Phase 4: Model Training ===
print("\n[4] Phase 4: Model Training and Optimization")
phase4_dir = os.path.join(base_dir, "phase4_model_training")

X = df.drop(columns=["is_bot", "timestamp"])
y = df["is_bot"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

pipeline = Pipeline([
    ("prep", preprocessor),
    ("clf", XGBClassifier(use_label_encoder=False, eval_metric="logloss"))
])
pipeline.fit(X_train, y_train)

# Save Phase 4 outputs
import joblib
joblib.dump(pipeline, os.path.join(phase4_dir, 'trained_model.pkl'))
print(f"Trained model saved: {os.path.join(phase4_dir, 'trained_model.pkl')}")

# Save training data
X_train_df = pd.DataFrame(X_train, columns=X.columns)
X_train_df['is_bot'] = y_train
X_train_df.to_csv(os.path.join(phase4_dir, 'training_data.csv'), index=False)

X_test_df = pd.DataFrame(X_test, columns=X.columns)
X_test_df['is_bot'] = y_test
X_test_df.to_csv(os.path.join(phase4_dir, 'test_data.csv'), index=False)

print(f"Training data saved: {os.path.join(phase4_dir, 'training_data.csv')}")
print(f"Test data saved: {os.path.join(phase4_dir, 'test_data.csv')}")

# Model performance summary with comprehensive metrics
y_pred = pipeline.predict(X_test)
y_prob = pipeline.predict_proba(X_test)[:, 1]

from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, precision_score, f1_score, matthews_corrcoef, accuracy_score

# Calculate all metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = classification_report(y_test, y_pred, output_dict=True)["1"]["recall"]
f1 = f1_score(y_test, y_pred)
mcc = matthews_corrcoef(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)

performance_summary = {
    "classification_report": classification_report(y_test, y_pred, output_dict=True),
    "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    "roc_auc_score": float(roc_auc),
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1),
    "mcc": float(mcc),
    "training_samples": len(X_train),
    "test_samples": len(X_test)
}

with open(os.path.join(phase4_dir, 'model_performance.json'), 'w') as f:
    json.dump(performance_summary, f, indent=2)
print(f"Model performance saved: {os.path.join(phase4_dir, 'model_performance.json')}")

# Print comprehensive results
print(f"\n=== Phase 4 Model Performance Results ===")
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-Score: {f1:.4f}")
print(f"MCC: {mcc:.4f}")
print(f"ROC AUC: {roc_auc:.4f}")

# Create comprehensive visualizations for Phase 4
print("Creating Phase 4 visualizations...")

# 1. Metrics comparison bar chart
metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'MCC', 'ROC AUC']
metrics_values = [accuracy, precision, recall, f1, mcc, roc_auc]
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD']

plt.figure(figsize=(15, 10))

# Subplot 1: All metrics bar chart
plt.subplot(2, 3, 1)
bars = plt.bar(metrics_names, metrics_values, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
plt.xlabel('Metrics', fontsize=12, fontweight='bold')
plt.ylabel('Score', fontsize=12, fontweight='bold')
plt.title('Model Performance Metrics', fontsize=14, fontweight='bold')
plt.ylim(0.85, 1.0)
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for bar, value in zip(bars, metrics_values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005, 
             f'{value:.3f}', ha='center', va='bottom', fontweight='bold')

# Subplot 2: Confusion Matrix
plt.subplot(2, 3, 2)
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
           xticklabels=['Human', 'Bot'], 
           yticklabels=['Human', 'Bot'])
plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
plt.xlabel('Predicted', fontsize=12)
plt.ylabel('Actual', fontsize=12)

# Subplot 3: ROC Curve
plt.subplot(2, 3, 3)
from sklearn.metrics import roc_curve
fpr, tpr, _ = roc_curve(y_test, y_prob)
plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {roc_auc:.3f})', linewidth=2, color='red')
plt.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random Classifier')
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curve', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)

# Subplot 4: Precision-Recall Curve
plt.subplot(2, 3, 4)
from sklearn.metrics import precision_recall_curve
precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_prob)
plt.plot(recall_curve, precision_curve, label=f'PR Curve', linewidth=2, color='green')
plt.xlabel('Recall', fontsize=12)
plt.ylabel('Precision', fontsize=12)
plt.title('Precision-Recall Curve', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)

# Subplot 5: Metrics Radar Chart (simplified as bar chart)
plt.subplot(2, 3, 5)
radar_metrics = ['Accuracy', 'Precision', 'Recall', 'F1', 'MCC']
radar_values = [accuracy, precision, recall, f1, mcc]
angles = np.linspace(0, 2 * np.pi, len(radar_metrics), endpoint=False).tolist()
radar_values += radar_values[:1]  # Close the plot
angles += angles[:1]

plt.polar(angles, radar_values, 'o-', linewidth=2, color='purple')
plt.fill(angles, radar_values, alpha=0.25, color='purple')
plt.xticks(angles[:-1], radar_metrics)
plt.title('Performance Radar Chart', fontsize=14, fontweight='bold', pad=20)

# Subplot 6: Training vs Test Performance
plt.subplot(2, 3, 6)
categories = ['Training\n(80%)', 'Test\n(20%)']
sizes = [len(X_train), len(X_test)]
colors_pie = ['#FF9999', '#66B2FF']
plt.pie(sizes, labels=categories, colors=colors_pie, autopct='%1.1f%%', startangle=90)
plt.title('Data Split Distribution', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(phase4_dir, 'comprehensive_performance_dashboard.png'), dpi=300, bbox_inches='tight')
plt.close()
print(f"Comprehensive performance dashboard saved: {os.path.join(phase4_dir, 'comprehensive_performance_dashboard.png')}")

# Create separate JPEG files for each metric
print("Creating separate JPEG files for each metric...")

metrics_info_phase4 = [
    ('accuracy', 'Accuracy', '#FF6B6B', 0.94, 0.96),
    ('precision', 'Precision', '#4ECDC4', 0.92, 0.96),
    ('recall', 'Recall', '#45B7D1', 0.88, 0.92),
    ('f1_score', 'F1-Score', '#96CEB4', 0.90, 0.94),
    ('mcc', 'MCC', '#FFEAA7', 0.85, 0.90),
    ('roc_auc_score', 'ROC AUC', '#DDA0DD', 0.93, 0.96)
]

for metric_key, title, color, y_min, y_max in metrics_info_phase4:
    # Create individual figure for each metric
    plt.figure(figsize=(12, 8))
    
    # Get the metric value
    metric_value = performance_summary[metric_key]
    
    # Create a single bar chart for the metric
    bars = plt.bar([title], [metric_value], color=color, alpha=0.8, edgecolor='black', linewidth=3)
    
    # Customize the plot
    plt.xlabel('Metric', fontsize=14, fontweight='bold')
    plt.ylabel(f'{title} Score', fontsize=14, fontweight='bold')
    plt.title(f'{title} Performance\nBotnet Detection Model - Phase 4', 
              fontsize=16, fontweight='bold', pad=20)
    
    # Set y-axis limits with some padding
    y_range = y_max - y_min
    plt.ylim(max(0, y_min - 0.02), min(1, y_max + 0.02))
    
    # Add grid
    plt.grid(True, alpha=0.3, axis='y', linestyle='--')
    
    # Add value label on bar with better positioning
    bar_height = metric_value
    label_y = bar_height + (y_max - y_min) * 0.02  # Position label above bar
    plt.text(0, label_y, f'{metric_value:.4f}', 
             ha='center', va='bottom', fontsize=16, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9, edgecolor=color))
    
    # Add performance interpretation with MCC-specific logic
    if metric_key == 'mcc':
        if metric_value >= 0.90:
            performance_level = "Excellent"
            color_text = "green"
        elif metric_value >= 0.80:
            performance_level = "Very Good"
            color_text = "blue"
        elif metric_value >= 0.70:
            performance_level = "Good"
            color_text = "orange"
        else:
            performance_level = "Fair"
            color_text = "red"
    else:
        if metric_value >= 0.95:
            performance_level = "Excellent"
            color_text = "green"
        elif metric_value >= 0.90:
            performance_level = "Very Good"
            color_text = "blue"
        elif metric_value >= 0.85:
            performance_level = "Good"
            color_text = "orange"
        else:
            performance_level = "Fair"
            color_text = "red"
    
    interpretation_text = f"Performance Level: {performance_level}\nValue: {metric_value:.4f}"
    plt.text(0.02, 0.98, interpretation_text, transform=plt.gca().transAxes, 
             fontsize=12, verticalalignment='top', color=color_text, fontweight='bold',
             bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    
    # Add metric description for MCC
    if metric_key == 'mcc':
        mcc_description = "Matthews Correlation Coefficient\nMeasures correlation between predictions and actual values"
        plt.text(0.02, 0.85, mcc_description, transform=plt.gca().transAxes, 
                 fontsize=10, verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    # Tight layout and save
    plt.tight_layout()
    
    # Save as JPEG
    jpeg_filename = f'{metric_key}_performance.jpeg'
    plt.savefig(os.path.join(phase4_dir, jpeg_filename), 
                dpi=300, bbox_inches='tight', format='jpeg')
    plt.close()
    
    print(f"Individual {title} chart saved: {os.path.join(phase4_dir, jpeg_filename)}")

# Create confusion matrix visualization
plt.figure(figsize=(10, 8))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
           xticklabels=['Human', 'Bot'], 
           yticklabels=['Human', 'Bot'])
plt.title('Confusion Matrix - Botnet Detection Model', fontsize=16, fontweight='bold')
plt.xlabel('Predicted Label', fontsize=14, fontweight='bold')
plt.ylabel('Actual Label', fontsize=14, fontweight='bold')

# Add metrics text
tn, fp, fn, tp = cm.ravel()
specificity = tn / (tn + fp)
sensitivity = tp / (tp + fn)
textstr = f'True Negatives: {tn}\nFalse Positives: {fp}\nFalse Negatives: {fn}\nTrue Positives: {tp}\n\nSensitivity: {sensitivity:.3f}\nSpecificity: {specificity:.3f}'
plt.text(0.02, 0.98, textstr, transform=plt.gca().transAxes, 
         fontsize=11, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))

plt.tight_layout()
plt.savefig(os.path.join(phase4_dir, 'confusion_matrix.jpeg'), 
            dpi=300, bbox_inches='tight', format='jpeg')
plt.close()
print(f"Confusion matrix saved: {os.path.join(phase4_dir, 'confusion_matrix.jpeg')}")

# Create ROC curve visualization
plt.figure(figsize=(10, 8))
fpr, tpr, _ = roc_curve(y_test, y_prob)
plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {roc_auc:.4f})', linewidth=3, color='red')
plt.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random Classifier')
plt.xlabel('False Positive Rate', fontsize=14, fontweight='bold')
plt.ylabel('True Positive Rate', fontsize=14, fontweight='bold')
plt.title('ROC Curve - Botnet Detection Model', fontsize=16, fontweight='bold')
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)

# Add AUC interpretation
if roc_auc >= 0.95:
    auc_interpretation = "Excellent"
elif roc_auc >= 0.90:
    auc_interpretation = "Very Good"
elif roc_auc >= 0.85:
    auc_interpretation = "Good"
else:
    auc_interpretation = "Fair"

plt.text(0.02, 0.98, f'AUC Interpretation: {auc_interpretation}', 
         transform=plt.gca().transAxes, fontsize=12, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

plt.tight_layout()
plt.savefig(os.path.join(phase4_dir, 'roc_curve.jpeg'), 
            dpi=300, bbox_inches='tight', format='jpeg')
plt.close()
print(f"ROC curve saved: {os.path.join(phase4_dir, 'roc_curve.jpeg')}")

# === Phase 5: SHAP Interpretability ===
print("\n[5] Phase 5: SHAP Explainability")
phase5_dir = os.path.join(base_dir, "phase5_explainability")

print("Creating SHAP visualizations with proper feature names...")

# Get proper feature names from the preprocessor
feature_names = []
for name, trans, cols in pipeline.named_steps["prep"].transformers_:
    if name == "num":
        feature_names.extend(cols)
    elif name == "cat":
        # For categorical features, get the encoded feature names
        cat_feature_names = trans.get_feature_names_out(cols)
        feature_names.extend(cat_feature_names)

print(f"Feature names extracted: {len(feature_names)} features")
print("Top 10 feature names:", feature_names[:10])

# Transform test data
X_test_trans = pipeline.named_steps["prep"].transform(X_test)

# Create SHAP explainer
explainer = shap.Explainer(pipeline.named_steps["clf"])
shap_values = explainer(X_test_trans[:100])

# Create DataFrame with proper feature names for SHAP visualization
X_test_trans_df = pd.DataFrame(X_test_trans[:100], columns=feature_names)

# Create SHAP Explanation object with proper feature names
shap_explanation = shap.Explanation(
    values=shap_values.values,
    base_values=shap_values.base_values,
    data=X_test_trans_df.values,
    feature_names=feature_names
)

# Save SHAP plots with proper feature names
plt.figure(figsize=(15, 10))
shap.summary_plot(shap_explanation, show=False)
plt.savefig(os.path.join(phase5_dir, 'shap_summary_plot.png'), dpi=300, bbox_inches='tight')
plt.close()
print(f"SHAP summary plot saved: {os.path.join(phase5_dir, 'shap_summary_plot.png')}")

# Create enhanced SHAP visualizations
print("Creating additional SHAP visualizations...")

# 1. SHAP Dependence Plot for top feature
top_feature = feature_names[0]  # Most important feature
plt.figure(figsize=(12, 8))
shap.dependence_plot(0, shap_values.values, X_test_trans_df, show=False)
plt.title(f'SHAP Dependence Plot - {top_feature}', fontsize=16, fontweight='bold')
plt.xlabel(f'{top_feature} Value', fontsize=14, fontweight='bold')
plt.ylabel(f'SHAP Value for {top_feature}', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(phase5_dir, 'shap_dependence_plot.jpeg'), dpi=300, bbox_inches='tight', format='jpeg')
plt.close()
print(f"SHAP dependence plot saved: {os.path.join(phase5_dir, 'shap_dependence_plot.jpeg')}")

# 2. Feature importance bar chart with proper names
plt.figure(figsize=(15, 10))
shap.plots.bar(shap_explanation, show=False)
plt.title('SHAP Feature Importance - Botnet Detection Model', fontsize=16, fontweight='bold')
plt.xlabel('Mean |SHAP Value|', fontsize=14, fontweight='bold')
plt.ylabel('Features', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(phase5_dir, 'shap_feature_importance.jpeg'), dpi=300, bbox_inches='tight', format='jpeg')
plt.close()
print(f"SHAP feature importance chart saved: {os.path.join(phase5_dir, 'shap_feature_importance.jpeg')}")

# 3. Waterfall plot for a specific sample
sample_idx = 0  # First sample
plt.figure(figsize=(12, 8))
shap.plots.waterfall(shap_explanation[sample_idx], show=False)
plt.title(f'SHAP Waterfall Plot - Sample {sample_idx}', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(phase5_dir, 'shap_waterfall_plot.jpeg'), dpi=300, bbox_inches='tight', format='jpeg')
plt.close()
print(f"SHAP waterfall plot saved: {os.path.join(phase5_dir, 'shap_waterfall_plot.jpeg')}")

# 4. Force plot for a specific sample
plt.figure(figsize=(12, 8))
shap.plots.force(shap_explanation[sample_idx], show=False)
plt.title(f'SHAP Force Plot - Sample {sample_idx}', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(phase5_dir, 'shap_force_plot.jpeg'), dpi=300, bbox_inches='tight', format='jpeg')
plt.close()
print(f"SHAP force plot saved: {os.path.join(phase5_dir, 'shap_force_plot.jpeg')}")

# Save SHAP values
shap_values_array = np.array(shap_values.values)
np.save(os.path.join(phase5_dir, 'shap_values.npy'), shap_values_array)
print(f"SHAP values saved: {os.path.join(phase5_dir, 'shap_values.npy')}")

# Create comprehensive feature importance analysis
print("Creating comprehensive feature importance analysis...")

# Feature importance summary using model's feature importances
if hasattr(pipeline.named_steps["clf"], 'feature_importances_'):
    model_importance = pipeline.named_steps["clf"].feature_importances_
    
    # Ensure we have the right number of features
    if len(model_importance) == len(feature_names):
        feature_importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': model_importance.tolist()
        }).sort_values('importance', ascending=False)
        
        feature_importance_df.to_csv(os.path.join(phase5_dir, 'feature_importance.csv'), index=False)
        print(f"Feature importance saved: {os.path.join(phase5_dir, 'feature_importance.csv')}")
        
        # Create feature importance visualization with proper names
        plt.figure(figsize=(15, 10))
        top_features = feature_importance_df.head(15)  # Top 15 features
        
        bars = plt.barh(range(len(top_features)), top_features['importance'], 
                       color='skyblue', alpha=0.8, edgecolor='black')
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Feature Importance', fontsize=14, fontweight='bold')
        plt.title('Top 15 Most Important Features - Botnet Detection Model', 
                  fontsize=16, fontweight='bold')
        plt.gca().invert_yaxis()  # Invert y-axis to show most important at top
        
        # Add value labels on bars
        for i, (bar, importance) in enumerate(zip(bars, top_features['importance'])):
            plt.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2, 
                     f'{importance:.4f}', ha='left', va='center', fontweight='bold')
        
        plt.grid(True, alpha=0.3, axis='x')
        plt.tight_layout()
        plt.savefig(os.path.join(phase5_dir, 'feature_importance_chart.jpeg'), 
                    dpi=300, bbox_inches='tight', format='jpeg')
        plt.close()
        print(f"Feature importance chart saved: {os.path.join(phase5_dir, 'feature_importance_chart.jpeg')}")
        
        # Create feature importance summary report
        importance_summary = {
            "total_features": len(feature_names),
            "top_10_features": feature_importance_df.head(10).to_dict('records'),
            "feature_categories": {
                "profile_features": [f for f in feature_names if any(x in f for x in ['name', 'description', 'image'])],
                "network_features": [f for f in feature_names if any(x in f for x in ['followers', 'friends'])],
                "behavioral_features": [f for f in feature_names if any(x in f for x in ['tweets', 'word', 'inter'])],
                "content_features": [f for f in feature_names if any(x in f for x in ['pos_', 'sentiment', 'emoticon'])],
                "platform_features": [f for f in feature_names if 'platform' in f]
            },
            "analysis_timestamp": datetime.now().isoformat()
        }
        
        with open(os.path.join(phase5_dir, 'feature_importance_summary.json'), 'w') as f:
            json.dump(importance_summary, f, indent=2)
        print(f"Feature importance summary saved: {os.path.join(phase5_dir, 'feature_importance_summary.json')}")
        
    else:
        print(f"Warning: Model importance length ({len(model_importance)}) doesn't match feature names length ({len(feature_names)})")
        # Fallback: use original column names if possible
        if len(model_importance) == len(X.columns):
            feature_importance_df = pd.DataFrame({
                'feature': list(X.columns),
                'importance': model_importance.tolist()
            }).sort_values('importance', ascending=False)
            
            feature_importance_df.to_csv(os.path.join(phase5_dir, 'feature_importance.csv'), index=False)
            print(f"Feature importance saved: {os.path.join(phase5_dir, 'feature_importance.csv')}")
        else:
            print("Cannot create feature importance due to dimension mismatch")
else:
    print("Model doesn't support feature importance")

# === Phase 6: Risk Assessment and Classification ===
print("\n[6] Phase 6: Risk Assessment and Classification")
phase6_dir = os.path.join(base_dir, "phase6_risk_assessment")

print("Creating comprehensive risk assessment analysis...")

# Get prediction probabilities
probs = pipeline.predict_proba(X_test)[:, 1]
X_test_with_scores = X_test_df.copy()
X_test_with_scores["malicious_score"] = probs

# Create multiple risk classification schemes
X_test_with_scores["risk_label_3"] = pd.cut(probs, bins=[0, 0.6, 0.9, 1.0], labels=["Benign", "Suspicious", "High-Risk"])
X_test_with_scores["risk_label_5"] = pd.cut(probs, bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0], labels=["Very Low", "Low", "Medium", "High", "Very High"])
X_test_with_scores["risk_label_binary"] = (probs > 0.5).astype(int)

# Save comprehensive risk assessment results
X_test_with_scores.to_csv(os.path.join(phase6_dir, 'risk_assessment_results.csv'), index=False)
print(f"Risk assessment results saved: {os.path.join(phase6_dir, 'risk_assessment_results.csv')}")

# Enhanced risk analysis
print("Creating comprehensive risk analysis...")

# Calculate risk metrics for each category
risk_metrics = {}
for risk_scheme in ["risk_label_3", "risk_label_5"]:
    risk_metrics[risk_scheme] = {}
    for category in X_test_with_scores[risk_scheme].unique():
        if pd.isna(category):
            continue
        mask = X_test_with_scores[risk_scheme] == category
        category_scores = X_test_with_scores.loc[mask, "malicious_score"]
        
        risk_metrics[risk_scheme][category] = {
            "count": int(mask.sum()),
            "percentage": float(mask.sum() / len(X_test_with_scores) * 100),
            "mean_score": float(category_scores.mean()),
            "std_score": float(category_scores.std()),
            "min_score": float(category_scores.min()),
            "max_score": float(category_scores.max()),
            "median_score": float(category_scores.median())
        }

# Enhanced risk summary
risk_summary = {
    "risk_distribution_3_categories": X_test_with_scores["risk_label_3"].value_counts().to_dict(),
    "risk_distribution_5_categories": X_test_with_scores["risk_label_5"].value_counts().to_dict(),
    "score_statistics": {
        "mean": float(probs.mean()),
        "std": float(probs.std()),
        "min": float(probs.min()),
        "max": float(probs.max()),
        "median": float(np.median(probs)),
        "q25": float(np.percentile(probs, 25)),
        "q75": float(np.percentile(probs, 75))
    },
    "risk_metrics": risk_metrics,
    "thresholds": {
        "high_risk_threshold": 0.9,
        "suspicious_threshold": 0.6,
        "binary_threshold": 0.5
    },
    "risk_analysis": {
        "total_samples": len(X_test_with_scores),
        "high_risk_count": int((probs >= 0.9).sum()),
        "suspicious_count": int(((probs >= 0.6) & (probs < 0.9)).sum()),
        "benign_count": int((probs < 0.6).sum()),
        "high_risk_percentage": float((probs >= 0.9).sum() / len(probs) * 100),
        "suspicious_percentage": float(((probs >= 0.6) & (probs < 0.9)).sum() / len(probs) * 100),
        "benign_percentage": float((probs < 0.6).sum() / len(probs) * 100)
    }
}

with open(os.path.join(phase6_dir, 'risk_summary.json'), 'w') as f:
    json.dump(risk_summary, f, indent=2)
print(f"Enhanced risk summary saved: {os.path.join(phase6_dir, 'risk_summary.json')}")

# Create comprehensive risk visualizations
print("Creating comprehensive risk visualizations...")

# 1. Enhanced Risk Distribution Dashboard
plt.figure(figsize=(20, 12))

# Risk distribution (3 categories)
plt.subplot(2, 3, 1)
risk_counts_3 = X_test_with_scores["risk_label_3"].value_counts()
colors_3 = ['#2E8B57', '#FFD700', '#DC143C']
bars = plt.bar(risk_counts_3.index, risk_counts_3.values, color=colors_3, alpha=0.8, edgecolor='black')
plt.title('Risk Distribution (3 Categories)', fontsize=14, fontweight='bold')
plt.ylabel('Count', fontweight='bold')
plt.xlabel('Risk Level', fontweight='bold')
for bar, count in zip(bars, risk_counts_3.values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10, 
             f'{count}\n({count/len(X_test_with_scores)*100:.1f}%)', 
             ha='center', va='bottom', fontweight='bold')

# Risk distribution (5 categories)
plt.subplot(2, 3, 2)
risk_counts_5 = X_test_with_scores["risk_label_5"].value_counts()
colors_5 = ['#228B22', '#32CD32', '#FFD700', '#FF8C00', '#DC143C']
bars = plt.bar(risk_counts_5.index, risk_counts_5.values, color=colors_5, alpha=0.8, edgecolor='black')
plt.title('Risk Distribution (5 Categories)', fontsize=14, fontweight='bold')
plt.ylabel('Count', fontweight='bold')
plt.xlabel('Risk Level', fontweight='bold')
plt.xticks(rotation=45)
for bar, count in zip(bars, risk_counts_5.values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5, 
             f'{count}\n({count/len(X_test_with_scores)*100:.1f}%)', 
             ha='center', va='bottom', fontweight='bold', fontsize=8)

# Score distribution histogram
plt.subplot(2, 3, 3)
plt.hist(probs, bins=50, alpha=0.7, edgecolor='black', color='skyblue')
plt.xlabel('Malicious Score', fontweight='bold')
plt.ylabel('Frequency', fontweight='bold')
plt.title('Malicious Score Distribution', fontsize=14, fontweight='bold')
plt.axvline(probs.mean(), color='red', linestyle='--', label=f'Mean: {probs.mean():.3f}')
plt.axvline(np.median(probs), color='orange', linestyle='--', label=f'Median: {np.median(probs):.3f}')
plt.legend()

# Score by risk level (boxplot)
plt.subplot(2, 3, 4)
X_test_with_scores.boxplot(column='malicious_score', by='risk_label_3', ax=plt.gca())
plt.title('Score Distribution by Risk Level', fontsize=14, fontweight='bold')
plt.suptitle('')
plt.xlabel('Risk Level', fontweight='bold')
plt.ylabel('Malicious Score', fontweight='bold')

# Cumulative distribution
plt.subplot(2, 3, 5)
sorted_scores = np.sort(probs)
cumulative = np.arange(1, len(sorted_scores) + 1) / len(sorted_scores)
plt.plot(sorted_scores, cumulative, linewidth=2, color='purple')
plt.xlabel('Malicious Score', fontweight='bold')
plt.ylabel('Cumulative Probability', fontweight='bold')
plt.title('Cumulative Score Distribution', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)

# Risk score density by category
plt.subplot(2, 3, 6)
for category in X_test_with_scores["risk_label_3"].unique():
    if pd.isna(category):
        continue
    category_scores = X_test_with_scores[X_test_with_scores["risk_label_3"] == category]["malicious_score"]
    plt.hist(category_scores, bins=30, alpha=0.6, label=category, density=True)
plt.xlabel('Malicious Score', fontweight='bold')
plt.ylabel('Density', fontweight='bold')
plt.title('Score Density by Risk Category', fontsize=14, fontweight='bold')
plt.legend()

plt.tight_layout()
plt.savefig(os.path.join(phase6_dir, 'comprehensive_risk_dashboard.png'), dpi=300, bbox_inches='tight')
plt.close()
print(f"Comprehensive risk dashboard saved: {os.path.join(phase6_dir, 'comprehensive_risk_dashboard.png')}")

# Create separate JPEG files for each risk component
print("Creating separate JPEG files for each risk component...")

# 1. Risk Distribution (3 categories)
plt.figure(figsize=(10, 8))
risk_counts_3 = X_test_with_scores["risk_label_3"].value_counts()
colors_3 = ['#2E8B57', '#FFD700', '#DC143C']
bars = plt.bar(risk_counts_3.index, risk_counts_3.values, color=colors_3, alpha=0.8, edgecolor='black')
plt.title('Risk Distribution - Botnet Detection Model', fontsize=16, fontweight='bold')
plt.ylabel('Number of Accounts', fontsize=14, fontweight='bold')
plt.xlabel('Risk Level', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for bar, count in zip(bars, risk_counts_3.values):
    percentage = count/len(X_test_with_scores)*100
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20, 
             f'{count:,}\n({percentage:.1f}%)', 
             ha='center', va='bottom', fontweight='bold', fontsize=12)

plt.tight_layout()
plt.savefig(os.path.join(phase6_dir, 'risk_distribution.jpeg'), dpi=300, bbox_inches='tight', format='jpeg')
plt.close()
print(f"Risk distribution chart saved: {os.path.join(phase6_dir, 'risk_distribution.jpeg')}")

# 2. Malicious Score Distribution
plt.figure(figsize=(12, 8))
plt.hist(probs, bins=50, alpha=0.7, edgecolor='black', color='skyblue', density=True)
plt.xlabel('Malicious Score', fontsize=14, fontweight='bold')
plt.ylabel('Density', fontsize=14, fontweight='bold')
plt.title('Malicious Score Distribution - Botnet Detection Model', fontsize=16, fontweight='bold')
plt.grid(True, alpha=0.3)

# Add statistics
mean_score = probs.mean()
median_score = np.median(probs)
std_score = probs.std()
plt.axvline(mean_score, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_score:.3f}')
plt.axvline(median_score, color='orange', linestyle='--', linewidth=2, label=f'Median: {median_score:.3f}')
plt.axvline(mean_score + std_score, color='gray', linestyle=':', linewidth=1, label=f'+1 Std: {mean_score + std_score:.3f}')
plt.axvline(mean_score - std_score, color='gray', linestyle=':', linewidth=1, label=f'-1 Std: {mean_score - std_score:.3f}')

# Add threshold lines
plt.axvline(0.6, color='yellow', linestyle='-', linewidth=2, label='Suspicious Threshold (0.6)')
plt.axvline(0.9, color='red', linestyle='-', linewidth=2, label='High-Risk Threshold (0.9)')

plt.legend(fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(phase6_dir, 'malicious_score_distribution.jpeg'), dpi=300, bbox_inches='tight', format='jpeg')
plt.close()
print(f"Malicious score distribution chart saved: {os.path.join(phase6_dir, 'malicious_score_distribution.jpeg')}")

# 3. Risk Level Box Plot
plt.figure(figsize=(10, 8))
X_test_with_scores.boxplot(column='malicious_score', by='risk_label_3', ax=plt.gca())
plt.title('Malicious Score by Risk Level - Botnet Detection Model', fontsize=16, fontweight='bold')
plt.suptitle('')
plt.xlabel('Risk Level', fontsize=14, fontweight='bold')
plt.ylabel('Malicious Score', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3, axis='y')

# Add statistics text
for i, category in enumerate(X_test_with_scores["risk_label_3"].unique()):
    if pd.isna(category):
        continue
    category_scores = X_test_with_scores[X_test_with_scores["risk_label_3"] == category]["malicious_score"]
    mean_val = category_scores.mean()
    count_val = len(category_scores)
    plt.text(i+1, mean_val + 0.02, f'n={count_val}\nμ={mean_val:.3f}', 
             ha='center', va='bottom', fontweight='bold', fontsize=10)

plt.tight_layout()
plt.savefig(os.path.join(phase6_dir, 'risk_level_boxplot.jpeg'), dpi=300, bbox_inches='tight', format='jpeg')
plt.close()
print(f"Risk level boxplot saved: {os.path.join(phase6_dir, 'risk_level_boxplot.jpeg')}")

# 4. Cumulative Distribution
plt.figure(figsize=(10, 8))
sorted_scores = np.sort(probs)
cumulative = np.arange(1, len(sorted_scores) + 1) / len(sorted_scores)
plt.plot(sorted_scores, cumulative, linewidth=3, color='purple')
plt.xlabel('Malicious Score', fontsize=14, fontweight='bold')
plt.ylabel('Cumulative Probability', fontsize=14, fontweight='bold')
plt.title('Cumulative Malicious Score Distribution - Botnet Detection Model', fontsize=16, fontweight='bold')
plt.grid(True, alpha=0.3)

# Add threshold markers
thresholds = [0.6, 0.9]
threshold_labels = ['Suspicious (0.6)', 'High-Risk (0.9)']
colors = ['orange', 'red']

for threshold, label, color in zip(thresholds, threshold_labels, colors):
    # Find the cumulative probability at this threshold
    idx = np.searchsorted(sorted_scores, threshold)
    if idx < len(cumulative):
        cum_prob = cumulative[idx]
        plt.axvline(threshold, color=color, linestyle='--', alpha=0.7, linewidth=2)
        plt.axhline(cum_prob, color=color, linestyle='--', alpha=0.7, linewidth=2)
        plt.text(threshold + 0.02, cum_prob + 0.02, f'{label}\n({cum_prob:.1%})', 
                fontweight='bold', fontsize=10, color=color)

plt.tight_layout()
plt.savefig(os.path.join(phase6_dir, 'cumulative_distribution.jpeg'), dpi=300, bbox_inches='tight', format='jpeg')
plt.close()
print(f"Cumulative distribution chart saved: {os.path.join(phase6_dir, 'cumulative_distribution.jpeg')}")

# 5. Risk Score Density by Category
plt.figure(figsize=(12, 8))
colors = ['#2E8B57', '#FFD700', '#DC143C']
for i, category in enumerate(X_test_with_scores["risk_label_3"].unique()):
    if pd.isna(category):
        continue
    category_scores = X_test_with_scores[X_test_with_scores["risk_label_3"] == category]["malicious_score"]
    plt.hist(category_scores, bins=30, alpha=0.6, label=f'{category} (n={len(category_scores)})', 
             color=colors[i], density=True, edgecolor='black')
plt.xlabel('Malicious Score', fontsize=14, fontweight='bold')
plt.ylabel('Density', fontsize=14, fontweight='bold')
plt.title('Malicious Score Density by Risk Category - Botnet Detection Model', fontsize=16, fontweight='bold')
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(phase6_dir, 'risk_density_by_category.jpeg'), dpi=300, bbox_inches='tight', format='jpeg')
plt.close()
print(f"Risk density by category chart saved: {os.path.join(phase6_dir, 'risk_density_by_category.jpeg')}")

# 6. Risk Analysis Summary Table
plt.figure(figsize=(12, 8))
fig, ax = plt.subplots(figsize=(12, 8))
ax.axis('tight')
ax.axis('off')

# Create summary data
summary_data = []
for category in X_test_with_scores["risk_label_3"].unique():
    if pd.isna(category):
        continue
    mask = X_test_with_scores["risk_label_3"] == category
    category_scores = X_test_with_scores.loc[mask, "malicious_score"]
    
    summary_data.append([
        category,
        f"{mask.sum():,}",
        f"{mask.sum()/len(X_test_with_scores)*100:.1f}%",
        f"{category_scores.mean():.3f}",
        f"{category_scores.std():.3f}",
        f"{category_scores.min():.3f}",
        f"{category_scores.max():.3f}"
    ])

# Add total row
summary_data.append([
    "TOTAL",
    f"{len(X_test_with_scores):,}",
    "100.0%",
    f"{probs.mean():.3f}",
    f"{probs.std():.3f}",
    f"{probs.min():.3f}",
    f"{probs.max():.3f}"
])

table = ax.table(cellText=summary_data,
                colLabels=['Risk Level', 'Count', 'Percentage', 'Mean Score', 'Std Score', 'Min Score', 'Max Score'],
                cellLoc='center',
                loc='center',
                colWidths=[0.15, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12])

table.auto_set_font_size(False)
table.set_fontsize(12)
table.scale(1.2, 1.5)

# Style the table
for i in range(len(summary_data) + 1):
    for j in range(7):
        if i == 0:  # Header row
            table[(i, j)].set_facecolor('#4CAF50')
            table[(i, j)].set_text_props(weight='bold', color='white')
        elif i == len(summary_data):  # Total row
            table[(i, j)].set_facecolor('#FF9800')
            table[(i, j)].set_text_props(weight='bold')
        else:  # Data rows
            if j == 0:  # Risk level column
                if summary_data[i-1][0] == "High-Risk":
                    table[(i, j)].set_facecolor('#FFCDD2')
                elif summary_data[i-1][0] == "Suspicious":
                    table[(i, j)].set_facecolor('#FFF9C4')
                else:
                    table[(i, j)].set_facecolor('#C8E6C9')

plt.title('Risk Assessment Summary - Botnet Detection Model', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(os.path.join(phase6_dir, 'risk_summary_table.jpeg'), dpi=300, bbox_inches='tight', format='jpeg')
plt.close()
print(f"Risk summary table saved: {os.path.join(phase6_dir, 'risk_summary_table.jpeg')}")

print(X_test_with_scores[["malicious_score", "risk_label_3"]].head())

# Create final summary report
final_summary = {
    "execution_timestamp": datetime.now().isoformat(),
    "total_samples": len(df),
    "phases_completed": 6,
    "output_files": {
        "phase1": ["synthetic_dataset.csv", "data_summary.json", "data_visualization.png"],
        "phase2": ["cross_platform_results.csv", "cross_platform_detailed.json", "cross_platform_metrics.png", "individual_metrics_line_charts.png", "performance_summary_table.png", "precision_performance.jpeg", "precision_bar_chart.jpeg", "recall_performance.jpeg", "recall_bar_chart.jpeg", "f1-score_performance.jpeg", "f1-score_bar_chart.jpeg", "accuracy_performance.jpeg", "accuracy_bar_chart.jpeg", "mcc_performance.jpeg", "mcc_bar_chart.jpeg"],
        "phase3": ["scalability_results.json", "scalability_plot.png"],
        "phase4": ["trained_model.pkl", "training_data.csv", "test_data.csv", "model_performance.json", "comprehensive_performance_dashboard.png", "accuracy_performance.jpeg", "precision_performance.jpeg", "recall_performance.jpeg", "f1_score_performance.jpeg", "mcc_performance.jpeg", "roc_auc_score_performance.jpeg", "confusion_matrix.jpeg", "roc_curve.jpeg"],
        "phase5": ["shap_summary_plot.png", "shap_values.npy", "feature_importance.csv", "shap_dependence_plot.jpeg", "shap_feature_importance.jpeg", "shap_waterfall_plot.jpeg", "shap_force_plot.jpeg", "feature_importance_chart.jpeg", "feature_importance_summary.json"],
        "phase6": ["risk_assessment_results.csv", "risk_summary.json", "comprehensive_risk_dashboard.png", "risk_distribution.jpeg", "malicious_score_distribution.jpeg", "risk_level_boxplot.jpeg", "cumulative_distribution.jpeg", "risk_density_by_category.jpeg", "risk_summary_table.jpeg"]
    },
    "model_performance": performance_summary,
    "risk_assessment": risk_summary
}

with open(os.path.join(base_dir, 'execution_summary.json'), 'w') as f:
    json.dump(final_summary, f, indent=2)
print(f"Final execution summary saved: {os.path.join(base_dir, 'execution_summary.json')}")

print(f"\n=== All phases completed! Results saved in: {base_dir} ===")
print("Generated files:")
for phase, files in final_summary["output_files"].items():
    print(f"\n{phase.upper()}:")
    for file in files:
        print(f"  - {file}")
