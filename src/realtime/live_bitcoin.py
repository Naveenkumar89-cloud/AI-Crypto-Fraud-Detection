import websocket
import json
import requests
import joblib

from risk_analyzer import calculate_risk


print("========================================")
print(" AI REAL-TIME BITCOIN FRAUD ANALYZER")
print("========================================")


# --------------------------------------------------
# 1. Load trained ML anomaly model
# --------------------------------------------------

print("\nLoading ML anomaly model...")

model = joblib.load(
    "models/bitcoin_isolation_forest.pkl"
)

print("ML model loaded successfully! ✅")


# --------------------------------------------------
# 2. Bitcoin APIs
# --------------------------------------------------

WS_URL = "wss://mempool.space/api/v1/ws"

API_URL = "https://mempool.space/api/tx/"


# --------------------------------------------------
# 3. Prevent duplicate transactions
# --------------------------------------------------

seen_txids = set()


# --------------------------------------------------
# 4. Get transaction details
# --------------------------------------------------

def get_transaction_details(txid):

    try:

        response = requests.get(
            API_URL + txid,
            timeout=20
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as error:

        print("\nCould not fetch transaction details:")
        print(error)

        return None


# --------------------------------------------------
# 5. Analyze live transaction
# --------------------------------------------------

def analyze_transaction(txid):

    transaction = get_transaction_details(txid)

    if transaction is None:
        return


    # --------------------------------------------------
    # Extract transaction features
    # --------------------------------------------------

    size = transaction.get(
        "size",
        0
    )

    weight = transaction.get(
        "weight",
        0
    )

    fee = transaction.get(
        "fee",
        0
    )

    inputs = transaction.get(
        "vin",
        []
    )

    outputs = transaction.get(
        "vout",
        []
    )


    input_count = len(inputs)

    output_count = len(outputs)


    # --------------------------------------------------
    # Calculate total output
    # --------------------------------------------------

    total_output = sum(
        output.get("value", 0)
        for output in outputs
    )


    btc_value = (
        total_output / 100_000_000
    )


    # --------------------------------------------------
    # Calculate fee rate
    # --------------------------------------------------

    if weight > 0:

        vbytes = weight / 4

        fee_rate = fee / vbytes

    else:

        fee_rate = 0


    # --------------------------------------------------
    # Create ML feature DataFrame
    # --------------------------------------------------

    import pandas as pd

    ml_features = pd.DataFrame(
        [[
            size,
            weight,
            fee,
            fee_rate,
            input_count,
            output_count,
            total_output,
            btc_value
        ]],
        columns=[
            "size",
            "weight",
            "fee",
            "fee_rate",
            "input_count",
            "output_count",
            "total_output_satoshis",
            "btc_value"
        ]
    )


    # --------------------------------------------------
    # ML prediction
    # --------------------------------------------------

    prediction = model.predict(
        ml_features
    )[0]


    anomaly_score = model.decision_function(
        ml_features
    )[0]


    # --------------------------------------------------
    # Rule-based risk analysis
    # --------------------------------------------------

    rule_risk = calculate_risk(
        transaction
    )


    # --------------------------------------------------
    # Determine ML result
    # --------------------------------------------------

    if prediction == -1:

        ml_result = "ANOMALY"

    else:

        ml_result = "NORMAL"


    # --------------------------------------------------
    # Display transaction
    # --------------------------------------------------

    print("\n========================================")
    print(" REAL-TIME BITCOIN TRANSACTION")
    print("========================================")

    print(
        f"\nTXID           : {txid}"
    )

    print(
        f"Size           : {size} bytes"
    )

    print(
        f"Weight         : {weight}"
    )

    print(
        f"Fee            : {fee} satoshis"
    )

    print(
        f"Fee Rate       : "
        f"{fee_rate:.2f} sat/vB"
    )

    print(
        f"Inputs         : {input_count}"
    )

    print(
        f"Outputs        : {output_count}"
    )

    print(
        f"BTC Value      : "
        f"{btc_value:.8f} BTC"
    )


    # --------------------------------------------------
    # ML result
    # --------------------------------------------------

    print("\n----------------------------------------")
    print(" ML ANOMALY DETECTION")
    print("----------------------------------------")

    print(
        f"ML Result      : {ml_result}"
    )

    print(
        f"Anomaly Score  : "
        f"{anomaly_score:.6f}"
    )


    if prediction == -1:

        print(
            "ML Status      : 🔴 UNUSUAL TRANSACTION"
        )

    else:

        print(
            "ML Status      : 🟢 NORMAL TRANSACTION"
        )


    # --------------------------------------------------
    # Rule-based risk result
    # --------------------------------------------------

    print("\n----------------------------------------")
    print(" TRANSACTION RISK ANALYSIS")
    print("----------------------------------------")

    print(
        f"Risk Score     : "
        f"{rule_risk['score']}"
    )


    if rule_risk["risk_level"] == "HIGH":

        print(
            "Risk Level     : 🔴 HIGH"
        )

    elif rule_risk["risk_level"] == "MEDIUM":

        print(
            "Risk Level     : 🟠 MEDIUM"
        )

    else:

        print(
            "Risk Level     : 🟢 LOW"
        )


    # --------------------------------------------------
    # Risk indicators
    # --------------------------------------------------

    if rule_risk["reasons"]:

        print("\nRisk Indicators:")

        for reason in rule_risk["reasons"]:

            print(
                f"- {reason}"
            )

    else:

        print("\nRisk Indicators:")

        print(
            "- No significant rule-based indicators"
        )


    # --------------------------------------------------
    # Final interpretation
    # --------------------------------------------------

    print("\n----------------------------------------")
    print(" FINAL INTERPRETATION")
    print("----------------------------------------")


    if prediction == -1:

        print(
            "⚠️ ML detected unusual transaction behavior."
        )

        print(
            "Further investigation is recommended."
        )

    else:

        print(
            "✅ ML did not detect unusual behavior."
        )

        print(
            "No anomaly detected by the current model."
        )


    print("\n========================================")
    print(" Analysis Completed")
    print("========================================")


# --------------------------------------------------
# 6. WebSocket connection
# --------------------------------------------------

def on_open(ws):

    print(
        "\nConnecting to Bitcoin mainnet..."
    )

    print(
        "Connected to Bitcoin mainnet! ✅"
    )

    print(
        "Waiting for NEW Bitcoin transactions...\n"
    )


    ws.send(
        json.dumps({
            "track-mempool-txids": True
        })
    )


# --------------------------------------------------
# 7. Receive new transactions
# --------------------------------------------------

def on_message(ws, message):

    try:

        data = json.loads(
            message
        )


        if "mempool-txids" not in data:

            return


        added_transactions = data[
            "mempool-txids"
        ].get(
            "added",
            []
        )


        for txid in added_transactions:

            # Ignore duplicates
            if txid in seen_txids:

                continue


            seen_txids.add(
                txid
            )


            print("\n----------------------------------------")

            print(
                "🚨 NEW BITCOIN TRANSACTION DETECTED"
            )

            print("----------------------------------------")

            print(
                f"TXID: {txid}"
            )


            analyze_transaction(
                txid
            )


    except Exception as error:

        print(
            "\n❌ Error processing transaction:"
        )

        print(error)


# --------------------------------------------------
# 8. WebSocket errors
# --------------------------------------------------

def on_error(ws, error):

    print(
        "\n❌ WebSocket Error:"
    )

    print(error)


# --------------------------------------------------
# 9. Connection closed
# --------------------------------------------------

def on_close(
    ws,
    close_status_code,
    close_msg
):

    print(
        "\nConnection closed."
    )


# --------------------------------------------------
# 10. Start WebSocket
# --------------------------------------------------

ws = websocket.WebSocketApp(

    WS_URL,

    on_open=on_open,

    on_message=on_message,

    on_error=on_error,

    on_close=on_close
)


ws.run_forever()