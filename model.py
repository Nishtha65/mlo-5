import os
import mlflow
import mlflow.sklearn
from sqlalchemy import create_engine, text
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split


# ================================================================
# 1️⃣ CONFIGURATION
# ================================================================
DB_USER = "mlflow_user"
DB_PASSWORD = ""  # No password
DB_HOST = "localhost"
DB_PORT = 3306
DB_NAME = "mlflow"

# MySQL backend URI
BACKEND_STORE_URI = f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

# Artifact root (Google Cloud Storage bucket)
ARTIFACT_ROOT = "gs://mlo-5/mlflow-artifacts"

# MLflow tracking server URI
TRACKING_URI = "http://34.126.223.115:8100"

print("\n======================")
print("🔧 MLflow Configuration")
print("======================")
print(f"Backend URI: {BACKEND_STORE_URI}")
print(f"Artifact Root: {ARTIFACT_ROOT}")
print(f"Tracking URI: {TRACKING_URI}\n")


# ================================================================
# 2️⃣ VERIFY DATABASE CONNECTION
# ================================================================
try:
    engine = create_engine(BACKEND_STORE_URI)
    with engine.connect() as conn:
        result = conn.execute(text("SELECT 1"))
        print(f"✅ Database connection successful (Result: {result.scalar()})\n")
except Exception as e:
    print(f"❌ Database connection failed: {e}")
    exit(1)


# ================================================================
# 3️⃣ CONFIGURE MLFLOW
# ================================================================
mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment("DecisionTree_Hyperparameter_Tuning")

print("✅ MLflow tracking URI set successfully.")
print("✅ Experiment configured: DecisionTree_Hyperparameter_Tuning\n")


# ================================================================
# 4️⃣ LOAD DATA
# ================================================================

# Load iris dataset from sklearn
iris = load_iris()

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42
)

# ================================================================
# 5️⃣ TRAIN + LOG MULTIPLE MODELS (Hyperparameter Tuning)
# ================================================================
best_accuracy = 0.0
best_params = None
best_run_id = None

param_grid = {
    "max_depth": [10, 20, 30],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2],
}

for depth in param_grid["max_depth"]:
    for split in param_grid["min_samples_split"]:
        for leaf in param_grid["min_samples_leaf"]:
            with mlflow.start_run() as run:
                # Train model
                dt_model = DecisionTreeClassifier(
                    max_depth=depth, min_samples_split=split, min_samples_leaf=leaf
                )
                dt_model.fit(X_train, y_train)
                accuracy = dt_model.score(X_test, y_test)

                # Log params and metrics
                mlflow.log_param("max_depth", depth)
                mlflow.log_param("min_samples_split", split)
                mlflow.log_param("min_samples_leaf", leaf)
                mlflow.log_metric("accuracy", accuracy)

                # Log model
                mlflow.sklearn.log_model(dt_model, artifact_path="model")

                print(
                    f"✅ Run complete: depth={depth}, split={split}, leaf={leaf}, accuracy={accuracy:.4f}"
                )

                # Track best model
                if accuracy > best_accuracy:
                    best_accuracy = accuracy
                    best_params = {
                        "max_depth": depth,
                        "min_samples_split": split,
                        "min_samples_leaf": leaf,
                    }
                    best_run_id = run.info.run_id

print("\n==============================")
print(f"🏆 Best Accuracy: {best_accuracy:.4f}")
print(f"📊 Best Params: {best_params}")
print(f"🆔 Best Run ID: {best_run_id}")
print("==============================\n")


# ================================================================
# 6️⃣ REGISTER BEST MODEL IN MLFLOW MODEL REGISTRY
# ================================================================
if best_run_id:
    model_uri = f"runs:/{best_run_id}/model"
    model_name = "DecisionTreeModel"
    print(f"📦 Registering best model to MLflow Model Registry as '{model_name}'...")
    result = mlflow.register_model(model_uri=model_uri, name=model_name)
    print(f"✅ Model registered successfully: {result.name} (version {result.version})\n")
else:
    print("⚠️ No valid run found to register a model.\n")


# ================================================================
# 7️⃣ PIPELINE SUCCESS SUMMARY
# ================================================================
print("🎯 MLflow Full Pipeline Completed Successfully!")
print("✅ Database backend verified")
print("✅ Experiment tracking active")
print("✅ Models and metrics logged to GCS & MLflow UI\n")
print(f"📍 Visit MLflow UI at: {TRACKING_URI}")
print(f"📦 Artifacts stored in: {ARTIFACT_ROOT}\n")
