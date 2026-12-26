
import pandas as pd

from app.ml_engine.pipeline import (
    train_and_evaluate,
    generate_predictions,
    save_trained_model,
    load_trained_model
)


def main():

    data = pd.read_csv("sample_data/sales_training.csv")

    result = train_and_evaluate(
        data=data,
        target_column="sales"
    )

    trained_model = result["trained_model"]
    evaluation = result["evaluation"]

    print("\nAURA MACHINE LEARNING ENGINE")
    print("=" * 40)

    print("\nMODEL EVALUATION")

    for metric, value in evaluation.items():
        print(f"{metric.upper()}: {value:.4f}")

    # Save the trained model
    model_path = save_trained_model(
        trained_model,
        model_path="models/aura_sales_model.joblib"
    )

    print("\nMODEL SAVED SUCCESSFULLY")
    print(model_path)

    # Load the saved model
    loaded_model = load_trained_model(
        model_path="models/aura_sales_model.joblib"
    )

    print("\nMODEL LOADED SUCCESSFULLY")

    # Prepare new business data
    new_data = pd.DataFrame({
        "advertising_spend": [11000, 12000, 15000]
    })

    # Generate predictions using the loaded model
    predictions = generate_predictions(
        loaded_model,
        new_data
    )

    print("\nSALES PREDICTIONS")
    print("=" * 40)

    for spend, prediction in zip(
        new_data["advertising_spend"],
        predictions
    ):

        print(
            f"Advertising Spend: ₹{spend:,.2f}"
            f" | Predicted Sales: ₹{prediction:,.2f}"
        )


if __name__ == "__main__":
    main()
