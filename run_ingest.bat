@echo off
cd /d C:\path\to\rag_app

REM Optional: set env vars here
REM set SLACK_WEBHOOK_URL=...
REM set DISCORD_WEBHOOK_URL=...

python ingest_all.py %*
