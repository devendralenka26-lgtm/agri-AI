import numpy as np
import pandas as pd
import logging
from flask import Flask, request, jsonify
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ------------------------------------------------
# Logging system
# ------------------------------------------------

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("AgriAI")

# ------------------------------------------------
# Flask app
# ------------------------------------------------

app = Flask(__name__)

# ------------------------------------------------
# Synthetic training dataset
# ------------------------------------------------

data = {
"N":[90,85,60,45,30,70,50,40,80,65,55,35,75,68],
"P":[40,35,55,30,20,50,45,25,38,48,40,22,37,44],
"K":[40,30,45,20,15,35,30,20,42,36,28,18,39,31],
"temperature":[25,27,22,20,18,24,23,21,26,24,22,19,28,26],
"humidity":[80,75,70,65,60,78,72,68,82,76,69,64,79,73],
"rainfall":[200,180,150,120,100,170,160,130,210,190,140,110,175,165],
"crop":["Rice","Rice","Maize","Wheat","Barley","Rice","Maize","Wheat",
        "Rice","Rice","Maize","Barley","Rice","Maize"]
}

df = pd.DataFrame(data)

# ------------------------------------------------
# Feature engineering
# ------------------------------------------------

def feature_engineering(df):

    df = df.copy()

    df["soil_health"] = (df["N"] + df["P"] + df["K"]) / 3
    df["climate_index"] = (df["temperature"] + df["humidity"]) / 2
    df["water_index"] = df["rainfall"] * df["humidity"]

    return df


df = feature_engineering(df)

X = df.drop("crop",axis=1)
y = df["crop"]

# ------------------------------------------------
# Data split
# ------------------------------------------------

X_train,X_test,y_train,y_test = train_test_split(
X,y,test_size=0.2,random_state=42
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ------------------------------------------------
# AI Models
# ------------------------------------------------

rf_model = RandomForestClassifier(n_estimators=300)

nn_model = MLPClassifier(
hidden_layer_sizes=(128,64,32),
max_iter=3000
)

gb_model = GradientBoostingClassifier()

rf_model.fit(X_train,y_train)
nn_model.fit(X_train,y_train)
gb_model.fit(X_train,y_train)

logger.info("All AI models trained")

# ------------------------------------------------
# Accuracy monitoring
# ------------------------------------------------

def evaluate_models():

    rf_acc = accuracy_score(y_test, rf_model.predict(X_test))
    nn_acc = accuracy_score(y_test, nn_model.predict(X_test))
    gb_acc = accuracy_score(y_test, gb_model.predict(X_test))

    return {
        "RandomForest": rf_acc,
        "NeuralNetwork": nn_acc,
        "GradientBoost": gb_acc
    }

# ------------------------------------------------
# Ensemble system
# ------------------------------------------------

def ensemble_prediction(features):

    rf_pred = rf_model.predict(features)[0]
    nn_pred = nn_model.predict(features)[0]
    gb_pred = gb_model.predict(features)[0]

    votes = [rf_pred,nn_pred,gb_pred]

    final = max(set(votes), key=votes.count)

    rf_prob = np.max(rf_model.predict_proba(features))
    nn_prob = np.max(nn_model.predict_proba(features))
    gb_prob = np.max(gb_model.predict_proba(features))

    confidence = np.mean([rf_prob,nn_prob,gb_prob])

    return final,confidence,votes

# ------------------------------------------------
# Yield prediction AI
# ------------------------------------------------

yield_model = LinearRegression()

yield_y = np.random.randint(2,5,size=len(X))

yield_model.fit(X_train,yield_y)

def predict_yield(features):

    prediction = yield_model.predict(features)

    return float(prediction[0])

# ------------------------------------------------
# Price forecasting
# ------------------------------------------------

price_model = LinearRegression()

price_history = np.arange(1,15).reshape(-1,1)

prices = np.array([20,21,23,22,24,26,27,29,30,31,33,35,36,38])

price_model.fit(price_history,prices)

def predict_price(days):

    return float(price_model.predict([[days]])[0])

# ------------------------------------------------
# Spoilage prediction
# ------------------------------------------------

def spoilage_risk(temp,humidity,days):

    risk = (temp*0.3)+(humidity*0.4)+(days*0.3)

    if risk>70:
        return "High"
    elif risk>50:
        return "Medium"
    return "Low"

# ------------------------------------------------
# Market decision AI
# ------------------------------------------------

def sell_store(current_price,predicted_price,spoilage):

    if spoilage=="High":
        return "Sell Immediately"

    if predicted_price>current_price:
        return "Store Crop"

    return "Sell Now"

# ------------------------------------------------
# Full AI pipeline
# ------------------------------------------------

def run_full_ai(data):

    df = pd.DataFrame([data])

    df = feature_engineering(df)

    features = scaler.transform(df)

    crop,confidence,votes = ensemble_prediction(features)

    yield_pred = predict_yield(features)

    future_price = predict_price(data["future_days"])

    spoilage = spoilage_risk(
        data["temperature"],
        data["humidity"],
        data["storage_days"]
    )

    decision = sell_store(
        data["current_price"],
        future_price,
        spoilage
    )

    return {
        "crop_prediction":crop,
        "confidence":round(confidence*100,2),
        "model_votes":votes,
        "expected_yield_tons":yield_pred,
        "future_price":future_price,
        "spoilage_risk":spoilage,
        "market_decision":decision
    }

# ------------------------------------------------
# API endpoint
# ------------------------------------------------

@app.route("/agriculture-ai",methods=["POST"])

def agriculture_ai():

    data = request.json

    result = run_full_ai(data)

    return jsonify(result)

# ------------------------------------------------
# metrics endpoint
# ------------------------------------------------

@app.route("/metrics")

def metrics():

    return jsonify(evaluate_models())

# ------------------------------------------------
# server
# ------------------------------------------------

if __name__ == "__main__":

    logger.info("Starting Agriculture AI Engine")

    app.run(debug=True)