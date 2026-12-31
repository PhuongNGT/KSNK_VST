# -*- coding: utf-8 -*-
"""Local AI-side security administration for KSNK Connect 1.2.4-r6.

This tool edits only the Adapter security database on the AI machine. It never
prints integration tokens because the database stores token hashes only.
"""
from __future__ import annotations
import argparse, json, sqlite3, time, ipaddress
from pathlib import Path

BASE=Path(__file__).resolve().parent
DB=BASE/'integration_auto_security.db'
ALLOWED={'sessions:read','media:read','feedback:write','retrain:admin'}

def conn():
    c=sqlite3.connect(str(DB),timeout=30);c.row_factory=sqlite3.Row;return c

def list_clients():
    c=conn();rows=c.execute("SELECT client_id,first_ip,last_ip,status,created_at,last_seen_at,token_sync_due_at,scopes_json FROM clients ORDER BY created_at").fetchall();c.close()
    for r in rows:
        try: scopes=json.loads(r['scopes_json'] or '[]')
        except Exception: scopes=[]
        print(json.dumps({'client_id':r['client_id'],'status':r['status'],'first_ip':r['first_ip'],'last_ip':r['last_ip'],'scopes':scopes,'created_at':r['created_at'],'last_seen_at':r['last_seen_at'],'next_sync_at':r['token_sync_due_at']},ensure_ascii=False))

def set_scopes(cid, scopes):
    bad=set(scopes)-ALLOWED
    if bad: raise SystemExit('Scope không hợp lệ: '+', '.join(sorted(bad)))
    c=conn();r=c.execute('SELECT client_id,first_ip FROM clients WHERE client_id=?',(cid,)).fetchone()
    if not r: c.close();raise SystemExit('Không tìm thấy client_id')
    if 'retrain:admin' in scopes:
        try: local_only=ipaddress.ip_address(str(r['first_ip'] or '')).is_loopback
        except Exception: local_only=False
        if not local_only:
            c.close();raise SystemExit('Không cấp retrain:admin cho client KSNK từ xa; scope này chỉ dành cho client cục bộ trên máy AI.')
    c.execute('UPDATE clients SET scopes_json=? WHERE client_id=?',(json.dumps(sorted(set(scopes)),separators=(',',':')),cid));c.commit();c.close();print('PASS set-scopes',cid,','.join(sorted(set(scopes))))

def revoke(cid):
    c=conn();r=c.execute('SELECT 1 FROM clients WHERE client_id=?',(cid,)).fetchone()
    if not r:c.close();raise SystemExit('Không tìm thấy client_id')
    c.execute("UPDATE clients SET status='revoked',pending_token_hash=NULL,previous_token_hash=NULL WHERE client_id=?",(cid,));c.commit();c.close();print('PASS revoke',cid)

def reset_client(cid):
    c=conn();c.execute('DELETE FROM clients WHERE client_id=?',(cid,));n=c.total_changes;c.commit();c.close();print('PASS reset-client' if n else 'NOT_FOUND',cid)

def main():
    ap=argparse.ArgumentParser()
    sub=ap.add_subparsers(dest='cmd',required=True)
    sub.add_parser('list')
    p=sub.add_parser('set-scopes');p.add_argument('client_id');p.add_argument('scopes',nargs='+')
    p=sub.add_parser('revoke');p.add_argument('client_id')
    p=sub.add_parser('reset-client');p.add_argument('client_id')
    a=ap.parse_args()
    if a.cmd=='list':list_clients()
    elif a.cmd=='set-scopes':set_scopes(a.client_id,a.scopes)
    elif a.cmd=='revoke':revoke(a.client_id)
    elif a.cmd=='reset-client':reset_client(a.client_id)

if __name__=='__main__':main()
