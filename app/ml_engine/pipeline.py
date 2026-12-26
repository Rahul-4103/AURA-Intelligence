
from app.ml_engine.preprocessing import prepare_data
from app.ml_engine.trainer import train_model
from app.ml_engine.evaluator import evaluate_model
from app.ml_engine.predictor import predict_sales
from app.ml_engine.model_manager import save_model, load_model


def train_and_evaluate(
    data,
    target_column,
    test_size=0.2,
    random_state=42
):

    prepared_data = prepare_data(
        data=data,
        target_column=target_column,
        test_size=test_size,
        random_state=random_state
    )

    trained_model = train_model(prepared_data)

    evaluation = evaluate_model(
        trained_model=trained_model,
        prepared_data=prepared_data
    )

    return {
        "trained_model": trained_model,
        "prepared_data": prepared_data,
        "evaluation": evaluation
    }


def generate_predictions(trained_model, new_data):

    return predict_sales(
        trained_model=trained_model,
        new_data=new_data
    )


def save_trained_model(
    trained_model,
    model_path="models/aura_sales_model.joblib"
):

    return save_model(
        trained_model,
        model_path=model_path
    )


def load_trained_model(
    model_path="models/aura_sales_model.joblib"
):

    return load_model(model_path=model_path)
