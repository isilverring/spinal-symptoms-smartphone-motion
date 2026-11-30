from __future__ import annotations
from typing import Iterable
import numpy as np
import pandas as pd

def safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b not in (0, 0.0) and not pd.isna(b) else 0.0



def entropy_from_counts(values: Iterable[float]) -> float:
    arr = np.array(list(values), dtype=float)
    if arr.size == 0:
        return 0.0
    arr = arr[arr > 0]
    if arr.size == 0:
        return 0.0
    p = arr / arr.sum()
    return float(-(p * np.log2(p)).sum())



def _make_daily_aggregates(df: pd.DataFrame, late_night_start_hour: int, late_night_end_hour: int) -> pd.DataFrame:
    df = df.copy()
    df['date'] = df['timestamp'].dt.floor('D')
    df['hour'] = df['timestamp'].dt.hour
    df['is_late_night'] = (((df['hour'] >= late_night_start_hour) | (df['hour'] < late_night_end_hour)).astype(int))

    rows = []
    for (pid, date), g in df.groupby(['participant_id', 'date']):
        hourly_counts = g.groupby('hour').size()
        stream_counts = g.groupby('stream').size() if 'stream' in g.columns else pd.Series(dtype=float)
        activity_value = pd.to_numeric(g.get('activity_value', 1.0), errors='coerce').fillna(1.0)
        active_hours = int(g['hour'].nunique())
        event_count = int(len(g))
        max_hourly_count = float(hourly_counts.max()) if not hourly_counts.empty else 0.0
        fragmentation_index = 1.0 - safe_div(max_hourly_count, event_count) if event_count > 0 else 0.0
        burstiness_index = safe_div(hourly_counts.std(ddof=0), hourly_counts.mean()) if not hourly_counts.empty else 0.0
        row = {
            'participant_id': pid,
            'date': date,
            'event_count': event_count,
            'activity_sum': float(activity_value.sum()),
            'activity_mean': float(activity_value.mean()),
            'activity_std': float(activity_value.std(ddof=0)) if len(g) > 1 else 0.0,
            'activity_max': float(activity_value.max()),
            'active_hours': active_hours,
            'late_night_events': int(g['is_late_night'].sum()),
            'late_night_ratio': safe_div(g['is_late_night'].sum(), len(g)),
            'first_event_hour': int(g['hour'].min()),
            'last_event_hour': int(g['hour'].max()),
            'hourly_entropy': float(entropy_from_counts(hourly_counts.values)),
            'max_hourly_count': max_hourly_count,
            'hourly_count_cv': burstiness_index,
            'fragmentation_index': fragmentation_index,
            'weekend': int(date.dayofweek >= 5),
            'stream_diversity': int(stream_counts.shape[0]) if not stream_counts.empty else 0,
        }
        if not stream_counts.empty:
            for s, count in stream_counts.items():
                row[f'stream_count_{str(s).lower().replace(" ", "_")}'] = int(count)
        rows.append(row)
    return pd.DataFrame(rows).sort_values(['participant_id', 'date']).reset_index(drop=True)



def _add_rolling_features(daily: pd.DataFrame, lookback_days: int) -> pd.DataFrame:
    daily = daily.copy().sort_values(['participant_id', 'date'])
    all_feature_cols = [c for c in daily.columns if c not in {'participant_id', 'date'}]
    for col in all_feature_cols:
        for lag in range(1, lookback_days + 1):
            daily[f'{col}_lag{lag}'] = daily.groupby('participant_id')[col].shift(lag)
        daily[f'{col}_rollmean_{lookback_days}'] = daily.groupby('participant_id')[col].transform(lambda s: s.shift(1).rolling(lookback_days, min_periods=1).mean())
    return daily


