"""Verified IPC camera UID -> AI camera ID resolution; deny-by-default.

The file ipc_camera_mapping.json must be operator reviewed. Never infer a mapping
from display-name similarity or allow feedback itself to attest clock accuracy.
"""
import json, os, re
from pathlib import Path
from datetime import datetime, timedelta, timezone

BASE = Path(__file__).resolve().parent
CONFIG = BASE / 'ipc_camera_mapping.json'
AI_CAMERA_IDS = frozenset(('dsa_l6','pttn_l6','gmhs_1_2','gmhs_3_6','gmhs_7_10','gmhs_11_14','cam9','pm15'))


def resolve(source_reference, observation):
    ref = source_reference if isinstance(source_reference,dict) else {}
    obs = observation if isinstance(observation,dict) else {}
    uid = str(ref.get('camera_uid') or '').strip()
    if not uid:
        return None, 'camera_uid_missing'
    try:
        config = json.loads(CONFIG.read_text(encoding='utf-8'))
        entries = config.get('mappings')
        if not isinstance(entries, list):
            return None, 'mapping_config_invalid'
    except FileNotFoundError:
        return None, 'mapping_config_missing'
    except (ValueError, OSError):
        return None, 'mapping_config_invalid'
    matches = [m for m in entries if isinstance(m,dict) and str(m.get('ipc_camera_uid') or '').strip()==uid]
    if not matches:
        return None, 'camera_unmapped'
    if len(matches)!=1:
        return None, 'camera_mapping_ambiguous'
    m=matches[0]
    ai=str(m.get('ai_camera_id') or '').strip()
    if m.get('verified') is not True or ai not in AI_CAMERA_IDS:
        return None, 'camera_mapping_unverified'
    # Both sides must independently attest that device time has been mapped to wall clock.
    if m.get('clock_verified') is not True or ref.get('wall_clock_verified') is not True:
        return None, 'clock_unverified'
    # Explicit origin is the recorder's timestamp of second zero of the exported observation.
    origin=str(ref.get('observation_origin') or '').strip()
    if not origin:
        return None, 'observation_origin_missing'
    try:
        # Recorder's naive wall-clock is Asia/Ho_Chi_Minh (+07); offset-aware is respected.
        dt=datetime.fromisoformat(origin.replace('Z','+00:00'))
        if dt.tzinfo is None:
            dt=dt.replace(tzinfo=timezone(timedelta(hours=7)))
        begin=float(obs['startSec']); end=float(obs['endSec'])
        if not (0<=begin<=end<=86400):
            return None, 'observation_invalid'
        start=(dt+timedelta(seconds=begin)).isoformat()
        stop=(dt+timedelta(seconds=end)).isoformat()
    except (ValueError, TypeError, OverflowError, KeyError):
        return None, 'observation_time_invalid'
    return {'camera_ai_id':ai,'ipc_camera_uid':uid,'verified_wall_clock':True,
            'start_at':start,'end_at':stop}, 'verified'
