# Running Bizlytics AI

This guide explains how to run Bizlytics AI on Windows after receiving the ZIP file.

The app uses two processes:

- A Python API running on port `8000`
- A web app running on port `5173`

You must keep two PowerShell windows open while using the app.

## 1. Install the required software

Install the following software before starting:

- Python 3.11 or newer
- Node.js 20.19+ or 22.12+
- Visual Studio Code (optional, but recommended)

During Python installation, enable **Add Python to PATH**.

## 2. Extract the ZIP file

Right-click the ZIP file and select **Extract All**.

Open the extracted `bizz_v4` folder.

## 3. Open PowerShell in the project folder

Open the `bizz_v4` folder in File Explorer, right-click an empty area, and select **Open in Terminal** or **Open PowerShell window here**.

## 4. Set up the backend

Run these commands one at a time:

```powershell
cd back
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
cd ..
```

## 5. Create the configuration file

From the project folder, run:

```powershell
cd back
.\.venv\Scripts\python -m app.cli generate-secrets
```

The command prints two generated values. Keep them available for the next step.

Go back to the main `bizz_v4` folder and create a new file named `.env` next to `README.md`.

Put the following in `.env`, replacing the placeholder values with the values printed by the command:

```ini
JWT_SECRET=paste-the-first-generated-value-here
TOKEN_ENCRYPTION_KEY=paste-the-second-generated-value-here
AI_PROVIDER=none
```

Save the file. Keep `.env` private and do not share it.

## 6. Install the frontend

From the project folder, run:

```powershell
cd front
npm install
```

## 7. Start the backend

Open a second PowerShell window in the `bizz_v4` folder and run:

```powershell
cd back
.\.venv\Scripts\python -m alembic upgrade head
.\.venv\Scripts\python -m uvicorn app.main:app --reload --port 8000
```

Keep this window open.

## 8. Start the website

Open another PowerShell window in the `bizz_v4` folder and run:

```powershell
cd front
npm run dev
```

Keep this window open.

## 9. Open the app

Open this address in a browser:

**http://localhost:5173**

Create an account, then upload a CSV or Excel sales file. You can also paste a Google Sheet link shared as **Anyone with the link → Viewer**.

Always use `localhost`, not `127.0.0.1`. The sign-in cookie is tied to the host name.

## 10. Stop the app

In each PowerShell window, press:

```text
Ctrl+C
```

## Optional: create an administrator account

Sign-up creates a normal user. To create an administrator, run this from the `back` folder:

```powershell
.\.venv\Scripts\python -m app.cli create-admin --email you@example.com --name "Your Name"
```

The command asks for a password.

To promote an existing account, add `--promote`:

```powershell
.\.venv\Scripts\python -m app.cli create-admin --email you@example.com --name "Your Name" --promote
```

## Optional: use AI-written insights

The default setting, `AI_PROVIDER=none`, uses the built-in summariser and requires no AI account.

To use a language model, configure `AI_PROVIDER`, `AI_MODEL`, and `AI_API_KEY` in `.env`. Add `AI_BASE_URL` when required by the provider.

## Optional: run with Docker

Docker must be installed and running. Create `.env` as described above, then run this from the project folder:

```powershell
docker compose up --build
```

Open **http://localhost:8000**.

## Tests and build

Frontend commands, run from `front`:

```powershell
npm test
npm run build
npm run lint
```

Backend tests, run from `back`:

```powershell
.\.venv\Scripts\python -m pytest
```

The complete backend test suite can take 15–20 minutes because it trains real machine-learning models.

## Troubleshooting

### `Port 5173 is already in use`

Another frontend server is running. Close it and run `npm run dev` again.

### `JWT_SECRET must be at least 32 characters`

The `.env` file is missing or incomplete. Repeat step 5.

### `AI_MODEL is required` or `AI_API_KEY is required`

Set `AI_PROVIDER=none` in `.env`, or complete the AI settings.

### The page loads but sign-in or data loading fails

Check that the backend PowerShell window is still running and has not reported an error.

### Sign-in returns to the login page

Use `http://localhost:5173` everywhere. Do not mix `localhost` and `127.0.0.1`.

### PowerShell says running scripts is disabled

Do not activate the virtual environment with `Activate.ps1`. Use the `.\.venv\Scripts\python` commands shown in this guide.

### Start with an empty database

Stop the API, delete `back\bizlytics.db`, then run:

```powershell
cd back
.\.venv\Scripts\python -m alembic upgrade head
```
