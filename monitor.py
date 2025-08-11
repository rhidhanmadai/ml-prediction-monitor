def check_prediction(prediction):
    """
    Checks if the prediction value is within expected range.
    You can modify this logic for your own ML model rules.
    """
    flagged = False
    reason = None
    
    if prediction < 0 or prediction > 100:  # Example threshold
        flagged = True
        reason = "Prediction out of expected range"

    return flagged, reason
