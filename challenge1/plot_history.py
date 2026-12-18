import pandas as pd
import matplotlib.pyplot as plt

for model in ["cnn", "vit"]:

    # Load the experimental results
    data = pd.read_csv(
        f"results/{model}_history.history.csv"
    )

    # Average the results across the 10 instances
    averages = data.groupby("epoch").mean(numeric_only=True)

    # Plot accuracy
    plt.figure()
    plt.plot(averages.index, averages["train_accuracy"], label="Training")
    plt.plot(averages.index, averages["val_accuracy"], label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title(f"{model.upper()} - Accuracy")
    plt.legend()
    plt.savefig(f"results/{model}_accuracy.png")
    plt.close()

    # Plot loss
    plt.figure()
    plt.plot(averages.index, averages["train_loss"], label="Training")
    plt.plot(averages.index, averages["val_loss"], label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"{model.upper()} - Loss")
    plt.legend()
    plt.savefig(f"results/{model}_loss.png")
    plt.close()