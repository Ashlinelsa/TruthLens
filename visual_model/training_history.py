
import json
from pathlib import Path


class TrainingHistory:

    def __init__(self):

        self.history = {
            "train_loss": [],
            "train_accuracy": [],
            "val_accuracy": []
        }

    def add_epoch(
        self,
        train_loss,
        train_accuracy,
        val_accuracy
    ):

        self.history["train_loss"].append(
            float(train_loss)
        )

        self.history["train_accuracy"].append(
            float(train_accuracy)
        )

        self.history["val_accuracy"].append(
            float(val_accuracy)
        )

    def save(self, file_path):

        file_path = Path(file_path)

        file_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(file_path, "w") as file:

            json.dump(
                self.history,
                file,
                indent=4
            )

        print("[INFO] Training history saved:", file_path)

    def display(self):

        print("\nTraining History")
        print("-" * 50)

        for epoch in range(len(self.history["train_loss"])):

            print(f"\nEpoch {epoch + 1}")

            print(
                "Training Loss:",
                round(self.history["train_loss"][epoch], 4)
            )

            print(
                "Training Accuracy:",
                round(self.history["train_accuracy"][epoch], 2),
                "%"
            )

            print(
                "Validation Accuracy:",
                round(self.history["val_accuracy"][epoch], 2),
                "%"
            )


if __name__ == "__main__":

    print("=" * 50)
    print("TruthLens AI - Training History Tracker")
    print("=" * 50)

    tracker = TrainingHistory()

    # Temporary demonstration values
    tracker.add_epoch(0.85, 72.5, 70.0)
    tracker.add_epoch(0.62, 81.0, 78.5)
    tracker.add_epoch(0.45, 87.0, 83.0)

    tracker.display()

    tracker.save(
        "reports/training_history_test.json"
    )

    print("\nTraining history tracker initialized successfully!")
