import streamlit as st
import requests
import joblib
import pandas as pd
import os
import sys
from datetime import datetime
from streamlit_autorefresh import st_autorefresh


# Add project root to Python path
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


from src.realtime.risk_analyzer import calculate_risk

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="AI Real-Time Bitcoin Analyzer",
    page_icon="₿",
    layout="wide"
)

# ==================================================
# TRANSACTION HISTORY STORAGE
# ==================================================

# ==================================================
# PERMANENT TRANSACTION HISTORY
# ==================================================

HISTORY_FILE = "data/transaction_history.csv"

os.makedirs("data", exist_ok=True)


if "transaction_history" not in st.session_state:

    if os.path.exists(HISTORY_FILE):

        st.session_state.transaction_history = (
            pd.read_csv(HISTORY_FILE)
            .to_dict("records")
        )

    else:

        st.session_state.transaction_history = []
# ==================================================
# PROFESSIONAL DASHBOARD STYLE
# ==================================================

st.markdown("""
<style>
.main-title {
    font-size: 42px;
    font-weight: 700;
    margin-bottom: 5px;
}

.subtitle {
    font-size: 18px;
    color: #666;
    margin-bottom: 20px;
}

.live-status {
    padding: 12px 18px;
    border-radius: 10px;
    background-color: #e8f8ee;
    color: #16803c;
    font-weight: 600;
    margin-bottom: 20px;
}

.metric-card {
    padding: 18px;
    border-radius: 12px;
    background-color: #f7f8fa;
    border: 1px solid #e2e4e8;
}

.section-title {
    font-size: 26px;
    font-weight: 650;
    margin-top: 25px;
}

.footer {
    text-align: center;
    color: #777;
    font-size: 14px;
    padding-top: 20px;
}
</style>
""", unsafe_allow_html=True)


# ==================================================
# AUTO REFRESH
# ==================================================

st_autorefresh(
    interval=5000,
    key="bitcoin_live_refresh"
)


# ==================================================
# LOAD MODEL
# ==================================================

@st.cache_resource
def load_model():

    return joblib.load(
        "models/bitcoin_isolation_forest.pkl"
    )


model = load_model()


# ==================================================
# SESSION STATE
# ==================================================

if "last_txid" not in st.session_state:

    st.session_state.last_txid = None


if "transaction" not in st.session_state:

    st.session_state.transaction = None


if "analysis" not in st.session_state:

    st.session_state.analysis = None


# ==================================================
# GET RECENT MEMPOOL TRANSACTIONS
# ==================================================

def get_recent_transactions():

    url = "https://mempool.space/api/mempool/recent"

    response = requests.get(
        url,
        timeout=10
    )

    response.raise_for_status()

    return response.json()


# ==================================================
# GET FULL TRANSACTION
# ==================================================

def get_transaction(txid):

    url = (
        "https://mempool.space/api/tx/"
        + txid
    )

    response = requests.get(
        url,
        timeout=10
    )

    response.raise_for_status()

    return response.json()


# ==================================================
# ANALYZE TRANSACTION
# ==================================================

def analyze_transaction(transaction):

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


    total_output = sum(
        output.get("value", 0)
        for output in outputs
    )


    btc_value = (
        total_output / 100_000_000
    )


    if weight > 0:

        fee_rate = (
            fee / (weight / 4)
        )

    else:

        fee_rate = 0


    # ----------------------------------------------
    # ML FEATURES
    # ----------------------------------------------

    features = pd.DataFrame(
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


    # ----------------------------------------------
    # ML PREDICTION
    # ----------------------------------------------

    prediction = model.predict(
        features
    )[0]


    anomaly_score = model.decision_function(
        features
    )[0]


    # ----------------------------------------------
    # RULE-BASED RISK
    # ----------------------------------------------

    risk = calculate_risk(
        transaction
    )


    return {
        "size": size,
        "weight": weight,
        "fee": fee,
        "fee_rate": fee_rate,
        "input_count": input_count,
        "output_count": output_count,
        "btc_value": btc_value,
        "prediction": prediction,
        "anomaly_score": anomaly_score,
        "risk": risk
    }


# ==================================================
# PAGE HEADER
# ==================================================

# ==================================================
# DASHBOARD HEADER
# ==================================================

st.markdown(
    '<div class="main-title">'
    '₿ AI-Based Real-Time Bitcoin Transaction Analyzer'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Live Bitcoin mainnet monitoring • Machine Learning '
    'anomaly detection • Real-time risk analysis'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="live-status">'
    '🟢 LIVE — CONNECTED TO BITCOIN MAINNET'
    '</div>',
    unsafe_allow_html=True
)



# ==================================================
# LIVE SYSTEM STATUS
# ==================================================


# ==================================================
# DASHBOARD SUMMARY
# ==================================================

history = st.session_state.transaction_history

total_transactions = len(history)

normal_transactions = sum(
    1
    for item in history
    if item["ML Result"] == "🟢 NORMAL"
)

anomaly_transactions = sum(
    1
    for item in history
    if item["ML Result"] == "🔴 ANOMALY"
)

if total_transactions > 0:
    anomaly_percentage = (
        anomaly_transactions / total_transactions
    ) * 100
else:
    anomaly_percentage = 0





high_risk_transactions = sum(
    1
    for item in history
    if item["Risk"] == "HIGH"
)


st.markdown(
    '<div class="section-title">'
    '📊 Transaction Summary'
    '</div>',
    unsafe_allow_html=True
)


summary_col1, summary_col2, summary_col3, summary_col4 = st.columns(4)


with summary_col1:
    st.metric(
        "🔢 Transactions Analyzed",
        total_transactions
    )


with summary_col2:
    st.metric(
        "🟢 Normal",
        normal_transactions
    )


with summary_col3:
    st.metric(
        "🔴 Anomalies",
        anomaly_transactions,
        f"{anomaly_percentage:.1f}%"
    )


with summary_col4:
    st.metric(
        "🚨 High Risk",
        high_risk_transactions
    )




st.markdown(
    '<div class="section-title">'
    '📡 System Status'
    '</div>',
    unsafe_allow_html=True
)

status_col1, status_col2, status_col3, status_col4 = st.columns(4)

with status_col1:
    st.metric(
        "Bitcoin Network",
        "MAINNET",
        "🟢 Connected"
    )

with status_col2:
    st.metric(
        "ML Model",
        "Isolation Forest",
        "🤖 Active"
    )

with status_col3:
    st.metric(
        "Monitoring",
        "LIVE",
        "📡 Active"
    )

with status_col4:
    st.metric(
        "Refresh",
        "5 sec",
        "🔄 Automatic"
    )



st.warning(
    "⚠️ An anomaly means unusual transaction behavior. "
    "It does not prove that a transaction is fraudulent."
)


# ==================================================
# FETCH NEW TRANSACTION
# ==================================================

try:

    recent_transactions = (
        get_recent_transactions()
    )


    if recent_transactions:

        # Most recent transaction
        latest = recent_transactions[0]

        txid = latest.get(
            "txid"
        )


        # Only process when a new transaction appears
        if txid != st.session_state.last_txid:

            try:

                transaction = get_transaction(
                    txid
                )


                analysis = analyze_transaction(
                    transaction
                )


                st.session_state.last_txid = txid

                st.session_state.transaction = (
                    transaction
                )

                st.session_state.analysis = (
                    analysis
                )


            except Exception as error:

                st.warning(
                    "New transaction detected, "
                    "but its details are temporarily unavailable."
                )


except Exception as error:

    st.error(
        "Unable to connect to the Bitcoin mempool API."
    )


# ==================================================
# DISPLAY CURRENT TRANSACTION
# ==================================================

transaction = st.session_state.transaction

analysis = st.session_state.analysis


if transaction is not None and analysis is not None:

    st.success(
        "🟢 LIVE — New Bitcoin transaction analyzed"
    )


    # ----------------------------------------------
    # TRANSACTION SUMMARY
    # ----------------------------------------------

    st.subheader(
        "₿ Latest Bitcoin Transaction"
    )

    # ==================================================
    # LIVE TRANSACTION STATISTICS
    # ==================================================

    stat_col1, stat_col2, stat_col3, stat_col4 = st.columns(4)

    with stat_col1:
        st.metric(
            "💰 BTC Value",
            f"{analysis['btc_value']:.8f}"
        )

    with stat_col2:
        st.metric(
            "💸 Fee",
            f"{analysis['fee']} sats"
        )

    with stat_col3:
        st.metric(
            "📥 Inputs",
            analysis["input_count"]
        )

    with stat_col4:
        st.metric(
            "📤 Outputs",
            analysis["output_count"]
        )


    st.code(
        transaction.get(
            "txid",
            ""
        ),
        language="text"
    )


    # ----------------------------------------------
    # DETAILS
    # ----------------------------------------------

    # ==================================================
    # TRANSACTION DETAILS
    # ==================================================

    st.markdown(
        '<div class="section-title">'
        '📋 Transaction Details'
        '</div>',
        unsafe_allow_html=True
    )

    detail_col1, detail_col2, detail_col3 = st.columns(3)

    with detail_col1:

        st.metric(
            "📦 Transaction Size",
            f"{analysis['size']} bytes"
        )

    with detail_col2:

        st.metric(
            "⚖️ Transaction Weight",
            analysis["weight"]
        )

    with detail_col3:

        st.metric(
            "💸 Fee Rate",
            f"{analysis['fee_rate']:.2f} sat/vB"
        )

    # ----------------------------------------------
    # ML RESULT
    # ----------------------------------------------

    # ==================================================
    # ML ANOMALY RESULT
    # ==================================================

    st.markdown(
        '<div class="section-title">'
        '🤖 Machine Learning Analysis'
        '</div>',
        unsafe_allow_html=True
    )

    if analysis["prediction"] == -1:

        st.error(
            "🔴 ANOMALY DETECTED — Unusual Transaction"
        )

        st.warning(
            "The Isolation Forest model detected "
            "characteristics that are unusual compared "
            "with its training data."
        )

    else:

        st.success(
            "🟢 NORMAL TRANSACTION — No Anomaly Detected"
        )

        st.info(
            "The Isolation Forest model did not detect "
            "unusual behavior in this transaction."
        )


    ml_col1, ml_col2 = st.columns(2)

    with ml_col1:

        st.metric(
            "🤖 ML Classification",
            "ANOMALY"
            if analysis["prediction"] == -1
            else "NORMAL"
        )

    with ml_col2:

        st.metric(
            "📊 Anomaly Score",
            f"{analysis['anomaly_score']:.6f}"
        )


    # ==================================================
    # RISK ANALYSIS
    # ==================================================

    st.markdown(
        '<div class="section-title">'
        '🛡️ Transaction Risk Analysis'
        '</div>',
        unsafe_allow_html=True
    )

    risk = analysis["risk"]

    # ==================================================
# COMBINED ASSESSMENT
# ==================================================

if analysis["prediction"] == -1:

    if risk["risk_level"] == "HIGH":
        assessment = "🔴 HIGH CONCERN"

    elif risk["risk_level"] == "MEDIUM":
        assessment = "🟠 ELEVATED CONCERN"

    else:
        assessment = "🟡 UNUSUAL ACTIVITY"

else:

    if risk["risk_level"] == "HIGH":
        assessment = "🟠 ELEVATED CONCERN"

    elif risk["risk_level"] == "MEDIUM":
        assessment = "🟡 MODERATE CONCERN"

    else:
        assessment = "🟢 LOW CONCERN"

    risk_col1, risk_col2 = st.columns(2)

    with risk_col1:

        st.metric(
            "🎯 Risk Score",
            risk["score"]
        )

    with risk_col2:

        if risk["risk_level"] == "HIGH":

            st.error(
                "🔴 HIGH RISK"
            )

        elif risk["risk_level"] == "MEDIUM":

            st.warning(
                "🟠 MEDIUM RISK"
            )

        else:

            st.success(
                "🟢 LOW RISK"
            )


    # ==================================================
    # RISK INDICATORS
    # ==================================================

    st.write(
        "**Risk Indicators**"
    )

    if risk["reasons"]:

        for reason in risk["reasons"]:

            st.write(
                "⚠️ " + reason
            )

        else:

           st.write(
            "✅ No significant rule-based risk indicators detected."
        )

           st.markdown(
    '<div class="section-title">'
    '🎯 Combined Assessment'
    '</div>',
    unsafe_allow_html=True
)

st.info(
    f"Final Assessment: {assessment}"
)


    # ==================================================
    # LIVE TRANSACTION HISTORY
    # ==================================================

    # ==================================================
# LIVE TRANSACTION HISTORY
# ==================================================

# ==================================================
# PERMANENT TRANSACTION HISTORY
# ==================================================

current_record = {
    "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "TXID": transaction["txid"],
    "BTC Value": f"{analysis['btc_value']:.8f}",

    "Fee (sats)": analysis["fee"],
    "ML Result": (
        "🔴 ANOMALY"
        if analysis["prediction"] == -1
        else "🟢 NORMAL"
    ),
    "Risk": risk["risk_level"]
}


# Check whether this transaction already exists
existing_txids = [
    item["TXID"]
    for item in st.session_state.transaction_history
]


# Add only new transactions
if current_record["TXID"] not in existing_txids:

    st.session_state.transaction_history.insert(
        0,
        current_record
    )


# Keep only latest 10 transactions
st.session_state.transaction_history = (
    st.session_state.transaction_history[:10]
)


# Save permanently to CSV
history_df = pd.DataFrame(
    st.session_state.transaction_history
)

history_df = history_df[
    [
        "Time",
        "TXID",
        "BTC Value",
        "Fee (sats)",
        "ML Result",
        "Risk"
    ]
]

history_df.to_csv(
    HISTORY_FILE,
    index=False
)


# ==================================================
# DISPLAY TRANSACTION HISTORY
# ==================================================

st.markdown(
    '<div class="section-title">'
    '📊 Recent Transaction History'
    '</div>',
    unsafe_allow_html=True
)


if st.session_state.transaction_history:

    def highlight_risk(row):
        styles = [""] * len(row)

        if row["ML Result"] == "🔴 ANOMALY":
            styles = ["background-color: #ffe5e5"] * len(row)

        elif row["Risk"] == "HIGH":
            styles = ["background-color: #ffd6d6"] * len(row)

        elif row["Risk"] == "MEDIUM":
            styles = ["background-color: #fff3cd"] * len(row)

        return styles


    styled_history = history_df.style.apply(
        highlight_risk,
        axis=1
    )


    event = st.dataframe(
        styled_history,
        width="stretch",
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row"
    )

    if event.selection.rows:

        selected_index = event.selection.rows[0]
        selected_tx = history_df.iloc[selected_index]

        st.markdown("### 🔎 Selected Transaction")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "💰 BTC Value",
            selected_tx["BTC Value"]
        )

        col2.metric(
            "💸 Fee",
            f'{selected_tx["Fee (sats)"]} sats'
        )

        col3.metric(
            "🤖 ML Result",
            selected_tx["ML Result"]
        )

        if selected_tx["Risk"] == "HIGH":
            col4.error("🛡️ HIGH RISK")
        elif selected_tx["Risk"] == "MEDIUM":
           col4.warning("🛡️ MEDIUM RISK")
        else:
           col4.success("🛡️ LOW RISK")

        st.markdown("#### 🔗 Transaction ID")

        st.code(
            selected_tx["TXID"],
            language=None
        )

        st.markdown("### 📥 Export Transaction History")

    with open(HISTORY_FILE, "rb") as file:
        st.download_button(
            "📥 Download CSV",
            data=file,
            file_name="bitcoin_transaction_history.csv",
            mime="text/csv",
            width="stretch"
        )

else:

    st.info(
        "Waiting for transaction history..."
    )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "Data source: Bitcoin mainnet mempool | "
    "ML model: Isolation Forest | "
    "Refresh interval: 5 seconds"
)