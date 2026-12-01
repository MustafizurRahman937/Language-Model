import os
import csv
import matplotlib.pyplot as plt

# ============================================================
# Dataset Distribution Chart for Chapter 4.2
# Reads directly from Human.csv and AI.csv
# ============================================================

current_directory = os.path.dirname(os.path.abspath(__file__))

human_file = os.path.join(current_directory, "Human.csv")
ai_file = os.path.join(current_directory, "AI.csv")

def count_data_rows(file_path):
    """Count data rows while ignoring the CSV header."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    with open(file_path, "r", encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        rows = list(reader)

    if not rows:
        return 0

    # First row is expected to be the header: text,label
    return max(0, len(rows) - 1)

human_count = count_data_rows(human_file)
ai_count = count_data_rows(ai_file)

labels = ["Human-written", "AI-generated"]
counts = [human_count, ai_count]

# Create colorful bars
plt.figure(figsize=(8, 5))

bars = plt.bar(
    labels,
    counts,
    width=0.55
)

plt.xlabel("Text Class", fontsize=12)
plt.ylabel("Number of Samples", fontsize=12)
plt.title(
    "Training Dataset Distribution",
    fontsize=14,
    fontweight="bold"
)

# Start y-axis at zero
plt.ylim(0, max(counts) * 1.15 if max(counts) > 0 else 1)

# Display exact count above each bar
for bar, count in zip(bars, counts):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + max(counts) * 0.02,
        str(count),
        ha="center",
        va="bottom",
        fontsize=12,
        fontweight="bold"
    )

plt.tight_layout()

output_file = os.path.join(
    current_directory,
    "dataset_distribution_training.png"
)

plt.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("=" * 55)
print("DATASET DISTRIBUTION")
print("=" * 55)
print(f"Human-written samples : {human_count}")
print(f"AI-generated samples  : {ai_count}")
print(f"Total samples         : {human_count + ai_count}")
print()
print("Figure saved successfully:")
print(output_file)
