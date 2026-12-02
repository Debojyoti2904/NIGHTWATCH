import sqlite3
from pathlib import Path
import json

SCHEMA = '''
CREATE TABLE IF NOT EXISTS visits(
 visit_id TEXT PRIMARY KEY, run_id TEXT, source TEXT, track_id INTEGER, zone_id TEXT,
 zone_name TEXT, start_time TEXT, end_time TEXT, dwell_sec REAL, night_dwell_sec REAL,
 reversals INTEGER, night_reversals INTEGER, confidence REAL, status TEXT,
 flags TEXT, rejected INTEGER, evidence_path TEXT);
CREATE TABLE IF NOT EXISTS alerts(
 event_id TEXT PRIMARY KEY, visit_id TEXT, run_id TEXT, timestamp TEXT,
 offset_sec REAL, zone_id TEXT, track_id INTEGER, event TEXT, reason TEXT,
 dwell_sec REAL, reversals INTEGER, evidence_path TEXT);
'''

class Store:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, timeout=10)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute('PRAGMA journal_mode=WAL')
        self.conn.executescript(SCHEMA)
    def visit(self, v, engine, run_id, source, evidence=None):
        self.conn.execute('''INSERT INTO visits VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(visit_id) DO UPDATE SET end_time=excluded.end_time,
        dwell_sec=excluded.dwell_sec, night_dwell_sec=excluded.night_dwell_sec,
        reversals=excluded.reversals, night_reversals=excluded.night_reversals,
        confidence=excluded.confidence, status=excluded.status, flags=excluded.flags,
        rejected=excluded.rejected, evidence_path=COALESCE(excluded.evidence_path,visits.evidence_path)''',
        (v.visit_id, run_id, str(source), v.track, v.zone.zone_id, v.zone.name,
        engine.clock(v.start).isoformat(), engine.clock(v.last).isoformat(), v.dwell,
        v.night_dwell, len(v.reversals), len(v.night_reversals),
        v.confidence_sum/max(v.samples,1), v.status, json.dumps(sorted(v.flags)), v.rejected, evidence))
    def alert(self, e, run_id, evidence):
        self.conn.execute('INSERT INTO alerts VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',
        (e['event_id'],e['visit_id'],run_id,e['timestamp'],e['offset_sec'],e['zone_id'],
         e['track_id'],e['event'],e['reason'],e['dwell_sec'],e['reversals'],evidence))
    def commit(self): self.conn.commit()
    def close(self): self.conn.close()
