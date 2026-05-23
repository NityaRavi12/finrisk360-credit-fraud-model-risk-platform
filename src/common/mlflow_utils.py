import mlflow


def setup_mlflow(experiment_name: str):
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment(experiment_name)


def log_metrics(metrics: dict):
    for key, value in metrics.items():
        mlflow.log_metric(key, float(value))


def log_params(params: dict):
    for key, value in params.items():
        mlflow.log_param(key, value)
