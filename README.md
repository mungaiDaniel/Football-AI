# Football AI

Premier League match-prediction and analysis app. Research tool only: it never places bets.
See [CLAUDE.md](CLAUDE.md) for the full project brief.

## Backend setup (Windows PowerShell)

Requires Python 3.11+ (developed on 3.12) and a local PostgreSQL 16.

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # then edit DATABASE_URL with your password
```

Create the database once (psql):

```sql
CREATE USER football WITH PASSWORD '<password>';
CREATE DATABASE football_ai OWNER football;
```

## Run

```powershell
cd backend
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload --port 8000
```

Check it: <http://localhost:8000/api/health> -> `{"status":"ok","db":"ok"}`
API docs: <http://localhost:8000/docs>

## Test

```powershell
cd backend
.\.venv\Scripts\Activate.ps1
pytest
```
