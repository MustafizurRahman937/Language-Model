import os
import re


# ============================================================
# FILE PATHS
# ============================================================

current_directory = os.path.dirname(
    os.path.abspath(__file__)
)

prototype_file = os.path.join(
    current_directory,
    "prototype_results.txt"
)

bert_file = os.path.join(
    current_directory,
    "bert_results.txt"
)

deberta_file = os.path.join(
    current_directory,
    "deberta_results.txt"
)

comparison_file = os.path.join(
    current_directory,
    "model_comparison.txt"
)


# ============================================================
# FUNCTION TO READ ACCURACY
# ============================================================

def read_accuracy(
    file_path,
    model_name
):

    if not os.path.exists(file_path):

        print(
            f"\nWarning: {model_name} result file "
            "was not found."
        )

        return None

    with open(
        file_path,
        "r",
        encoding="utf-8"
    ) as file:

        content = file.read()

    pattern = (
        rf"{re.escape(model_name)} Accuracy:\s*"
        rf"([0-9]+(?:\.[0-9]+)?)%"
    )

    match = re.search(
        pattern,
        content
    )

    if match:

        return float(
            match.group(1)
        )

    print(
        f"\nWarning: Could not find "
        f"{model_name} accuracy."
    )

    return None


# ============================================================
# READ MODEL RESULTS
# ============================================================

prototype_accuracy = read_accuracy(
    prototype_file,
    "Prototype"
)

bert_accuracy = read_accuracy(
    bert_file,
    "BERT"
)

deberta_accuracy = read_accuracy(
    deberta_file,
    "DeBERTa"
)


# ============================================================
# STORE AVAILABLE RESULTS
# ============================================================

models = {}

if prototype_accuracy is not None:

    models[
        "ALBERT-inspired Prototype"
    ] = prototype_accuracy

if bert_accuracy is not None:

    models[
        "BERT"
    ] = bert_accuracy

if deberta_accuracy is not None:

    models[
        "DeBERTa"
    ] = deberta_accuracy


# ============================================================
# DISPLAY COMPARISON
# ============================================================

print("\n==============================================")
print("             MODEL COMPARISON")
print("==============================================")

print(
    "\nModel                              Accuracy"
)

print(
    "----------------------------------------------"
)

for model_name, accuracy in models.items():

    print(
        f"{model_name:<35}"
        f"{accuracy:.2f}%"
    )


# ============================================================
# FIND BEST MODEL
# ============================================================

if len(models) > 0:

    best_model = max(
        models,
        key=models.get
    )

    best_accuracy = models[
        best_model
    ]

    print(
        "\n=============================================="
    )

    print(
        "              BEST MODEL"
    )

    print(
        "=============================================="
    )

    print(
        "\nBest Model:",
        best_model
    )

    print(
        "Accuracy:",
        f"{best_accuracy:.2f}%"
    )


# ============================================================
# CALCULATE DIFFERENCES
# ============================================================

if (
    prototype_accuracy is not None
    and bert_accuracy is not None
):

    prototype_vs_bert = (
        prototype_accuracy -
        bert_accuracy
    )

    print(
        "\nPrototype vs BERT:"
    )

    print(
        f"{prototype_vs_bert:+.2f} percentage points"
    )


if (
    prototype_accuracy is not None
    and deberta_accuracy is not None
):

    prototype_vs_deberta = (
        prototype_accuracy -
        deberta_accuracy
    )

    print(
        "\nPrototype vs DeBERTa:"
    )

    print(
        f"{prototype_vs_deberta:+.2f} percentage points"
    )


# ============================================================
# SAVE COMPARISON
# ============================================================

with open(
    comparison_file,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "MODEL COMPARISON\n"
    )

    file.write(
        "================\n\n"
    )

    file.write(
        "Model Accuracy Results\n"
    )

    file.write(
        "----------------------\n\n"
    )

    for model_name, accuracy in models.items():

        file.write(
            f"{model_name}: "
            f"{accuracy:.2f}%\n"
        )

    if len(models) > 0:

        file.write(
            "\nBest Model\n"
        )

        file.write(
            "----------\n"
        )

        file.write(
            f"Model: {best_model}\n"
        )

        file.write(
            f"Accuracy: "
            f"{best_accuracy:.2f}%\n"
        )

    if (
        prototype_accuracy is not None
        and bert_accuracy is not None
    ):

        file.write(
            "\nPrototype vs BERT\n"
        )

        file.write(
            "-----------------\n"
        )

        file.write(
            f"Difference: "
            f"{prototype_vs_bert:+.2f} "
            f"percentage points\n"
        )

    if (
        prototype_accuracy is not None
        and deberta_accuracy is not None
    ):

        file.write(
            "\nPrototype vs DeBERTa\n"
        )

        file.write(
            "--------------------\n"
        )

        file.write(
            f"Difference: "
            f"{prototype_vs_deberta:+.2f} "
            f"percentage points\n"
        )


# ============================================================
# COMPLETION MESSAGE
# ============================================================

print(
    "\n=============================================="
)

print(
    "       COMPARISON COMPLETED"
)

print(
    "=============================================="
)

print(
    "\nComparison saved successfully."
)

print(
    "Saved at:",
    comparison_file
)