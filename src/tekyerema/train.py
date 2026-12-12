"""Training script for Tekyerema language identification model."""

from sklearn.metrics import classification_report

from .data import ensure_dataset, prepare_training_data
from .model import train_model
from .export import export_pipeline


def main() -> None:
    """Main training execution."""
    # 1. Setup data
    ensure_dataset()
    X_train, y_train, X_test, y_test = prepare_training_data()

    # 2. Train model
    pipeline = train_model(X_train, y_train)

    # 3. Evaluate
    preds = pipeline.predict(X_test)
    print("\n--- Evaluation Report ---")
    print(classification_report(y_test, preds))

    # 4. Export and Quantize
    export_pipeline(pipeline)


if __name__ == "__main__":
    main()
