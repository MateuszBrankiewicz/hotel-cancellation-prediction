"""Etapy projektu. Każdy moduł udostępnia funkcję run(); uruchamianie: python -m hotel_cancellation."""

STAGES = {
    "eda": "hotel_cancellation.experiments.eda",
    "prepare": "hotel_cancellation.experiments.preparation",
    "models": "hotel_cancellation.experiments.model_comparison",
    "tuning": "hotel_cancellation.experiments.tuning",
    "mlp": "hotel_cancellation.experiments.neural_network",
    "evaluate": "hotel_cancellation.experiments.evaluation",
}
