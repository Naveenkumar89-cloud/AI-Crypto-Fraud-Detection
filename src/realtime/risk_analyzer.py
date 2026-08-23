def calculate_risk(transaction):
    """
    Calculate a transparent risk score
    from real Bitcoin transaction characteristics.

    This is a risk indicator, NOT proof of fraud.
    """

    score = 0
    reasons = []

    # ----------------------------------------
    # 1. Transaction size
    # ----------------------------------------

    size = transaction.get("size", 0)

    if size > 5000:
        score += 15
        reasons.append("Very large transaction size")

    elif size > 2000:
        score += 10
        reasons.append("Large transaction size")


    # ----------------------------------------
    # 2. Number of inputs
    # ----------------------------------------

    inputs = len(
        transaction.get("vin", [])
    )

    if inputs > 20:
        score += 20
        reasons.append("Very high number of inputs")

    elif inputs > 10:
        score += 10
        reasons.append("High number of inputs")


    # ----------------------------------------
    # 3. Number of outputs
    # ----------------------------------------

    outputs = len(
        transaction.get("vout", [])
    )

    if outputs > 20:
        score += 20
        reasons.append("Very high number of outputs")

    elif outputs > 10:
        score += 10
        reasons.append("High number of outputs")


    # ----------------------------------------
    # 4. Fee rate
    # ----------------------------------------

    fee = transaction.get("fee", 0)

    weight = transaction.get("weight", 0)

    if weight > 0:

        vbytes = weight / 4

        fee_rate = fee / vbytes

    else:

        fee_rate = 0


    if fee_rate > 500:
        score += 10
        reasons.append("Extremely high fee rate")

    elif fee_rate > 200:
        score += 5
        reasons.append("High fee rate")


    # ----------------------------------------
    # 5. Total output value
    # ----------------------------------------

    total_output = sum(
        output.get("value", 0)
        for output in transaction.get("vout", [])
    )

    btc_value = (
        total_output / 100_000_000
    )


    # Very large transaction value
    if btc_value > 100:
        score += 20
        reasons.append("Very large BTC transaction")

    elif btc_value > 10:
        score += 10
        reasons.append("Large BTC transaction")


    # ----------------------------------------
    # 6. Final risk level
    # ----------------------------------------

    if score >= 40:

        risk_level = "HIGH"

    elif score >= 20:

        risk_level = "MEDIUM"

    else:

        risk_level = "LOW"


    return {
        "score": score,
        "risk_level": risk_level,
        "fee_rate": fee_rate,
        "btc_value": btc_value,
        "reasons": reasons
    }

