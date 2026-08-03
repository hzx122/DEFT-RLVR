import json
from pathlib import Path

import pandas as pd


def json_safe_message(value):
    """Convert prompt/message structures to JSON-serializable data."""
    if isinstance(value, dict):
        return {str(k): json_safe_message(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe_message(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def parse_request_messages(value):
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    if isinstance(value, (list, dict)):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except Exception:
            return value
    return value


def serialize_request_messages(value):
    if value is None:
        return None
    return json.dumps(
        json_safe_message(value),
        ensure_ascii=False,
        separators=(',', ':'),
    )


def normalize_checkpoint_entry(value):
    if isinstance(value, dict) and 'prediction' in value:
        return value.get('prediction'), value.get('request_messages')
    return value, None


def is_prediction_record(value):
    return isinstance(value, dict) and 'prediction' in value


def make_prediction_record(prediction, request_messages=None):
    request_messages = parse_request_messages(request_messages)
    record = {
        'prediction': prediction,
        'request_messages': json_safe_message(request_messages),
    }
    if isinstance(prediction, dict) and 'prediction' in prediction:
        record['prediction'] = prediction.get('prediction')
        if 'extra_records' in prediction:
            record['extra_records'] = prediction.get('extra_records')
    return record


def get_record_prediction(value):
    if is_prediction_record(value):
        return value.get('prediction')
    return value


def get_record_request_messages(value):
    if is_prediction_record(value):
        return value.get('request_messages')
    return None


def get_record_extra_records(value):
    if is_prediction_record(value):
        return value.get('extra_records')
    return None
