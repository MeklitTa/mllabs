import json
import joblib
import numpy as np

# Load models
logistic_model = joblib.load("ml_models/logistic_model.pkl")
tree_model = joblib.load("ml_models/decision_tree_model.pkl")
feature_columns = joblib.load("ml_models/feature_columns.pkl")

def handler(request):
    try:
        data = json.loads(request.body)
        features_input = data.get("features", [])

        if not isinstance(features_input, list):
            return {"statusCode": 400, "body": json.dumps({"error": "Features must be a list"})}

        # Fill missing features
        if len(features_input) < len(feature_columns):
            features_input += [0] * (len(feature_columns) - len(features_input))
        elif len(features_input) > len(feature_columns):
            features_input = features_input[:len(feature_columns)]

        X_input = np.array([features_input])

        logistic_pred = logistic_model.predict(X_input)[0]
        tree_pred = tree_model.predict(X_input)[0]

        mapping = {"B": "Benign", "M": "Malignant"}
        logistic_pred = mapping.get(logistic_pred, logistic_pred)
        tree_pred = mapping.get(tree_pred, tree_pred)

        return {"statusCode": 200, "body": json.dumps({"logistic": logistic_pred, "tree": tree_pred})}

    except Exception as e:
        return {"statusCode": 500, "body": json.dumps({"error": str(e)})}
