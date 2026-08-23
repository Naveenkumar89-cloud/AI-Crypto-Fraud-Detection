import websocket
import json
import requests
import pandas as pd
import os
import time


print("========================================")
print(" LIVE BITCOIN TRANSACTION COLLECTOR")
print("========================================")

WS_URL = "wss://mempool.space/api/v1/ws"
API_URL = "https://mempool.space/api/tx/"

# Number of real transactions to collect
MAX_TRANSACTIONS = 100

# Store collected transactions
collected = []

# Prevent duplicates
seen_txids = set()


def get_transaction(txid):

    try:

        response = requests.get(
            API_URL + txid,
            timeout=20
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as error:

        print("Could not fetch transaction:", error)

        return None


def extract_features(transaction):

    size = transaction.get("size", 0)

    weight = transaction.get("weight", 0)

    fee = transaction.get("fee", 0)

    inputs = transaction.get("vin", [])

    outputs = transaction.get("vout", [])

    input_count = len(inputs)

    output_count = len(outputs)

    total_output = sum(
        output.get("value", 0)
        for output in outputs
    )

    btc_value = (
        total_output / 100_000_000
    )

    if weight > 0:

        vbytes = weight / 4

        fee_rate = fee / vbytes

    else:

        fee_rate = 0


    return {
        "txid": transaction.get("txid"),
        "size": size,
        "weight": weight,
        "fee": fee,
        "fee_rate": fee_rate,
        "input_count": input_count,
        "output_count": output_count,
        "total_output_satoshis": total_output,
        "btc_value": btc_value
    }


def save_dataset():

    os.makedirs(
        "data",
        exist_ok=True
    )

    df = pd.DataFrame(collected)

    output_file = (
        "data/live_bitcoin_transactions.csv"
    )

    df.to_csv(
        output_file,
        index=False
    )

    print("\n========================================")
    print(" COLLECTION COMPLETED")
    print("========================================")

    print(
        f"\nTransactions collected: {len(df)}"
    )

    print(
        f"Dataset saved to: {output_file}"
    )

    print("\nDataset preview:")
    print(df.head())


def on_open(ws):

    print("\nConnected to Bitcoin mainnet! ✅")

    print(
        f"Collecting {MAX_TRANSACTIONS} "
        "real transactions..."
    )

    print("Please wait...\n")

    ws.send(json.dumps({
        "track-mempool-txids": True
    }))


def on_message(ws, message):

    try:

        data = json.loads(message)

        if "mempool-txids" not in data:
            return

        added = data[
            "mempool-txids"
        ].get("added", [])


        for txid in added:

            if txid in seen_txids:
                continue

            seen_txids.add(txid)

            print(
                f"[{len(collected) + 1}/"
                f"{MAX_TRANSACTIONS}] "
                f"New transaction: {txid}"
            )

            transaction = get_transaction(txid)

            if transaction is None:
                continue

            features = extract_features(
                transaction
            )

            collected.append(features)

            print(
                f"  Value : "
                f"{features['btc_value']:.8f} BTC"
            )

            print(
                f"  Fee   : "
                f"{features['fee']} satoshis"
            )

            print(
                f"  Inputs: "
                f"{features['input_count']}"
            )

            print(
                f"  Outputs: "
                f"{features['output_count']}"
            )

            print()

            if len(collected) >= MAX_TRANSACTIONS:

                save_dataset()

                ws.close()

                return

            # Small delay to avoid hammering the API
            time.sleep(0.1)


    except Exception as error:

        print(
            "\nError processing transaction:"
        )

        print(error)


def on_error(ws, error):

    print("\n❌ WebSocket Error:")
    print(error)


def on_close(
    ws,
    close_status_code,
    close_msg
):

    print("\nConnection closed.")

    if len(collected) > 0:

        save_dataset()


ws = websocket.WebSocketApp(
    WS_URL,
    on_open=on_open,
    on_message=on_message,
    on_error=on_error,
    on_close=on_close
)


ws.run_forever()