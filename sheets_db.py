
import os
from datetime import datetime

import gspread
import pandas as pd
import streamlit as st
from oauth2client.service_account import ServiceAccountCredentials


class SheetsDB:
    """Google Sheets-backed storage for Budget Buddy.

    Env vars (recommended):
      - USERS_SHEET_ID            (Google Spreadsheet ID for Users)
      - TRANSACTIONS_SHEET_ID     (Google Spreadsheet ID for Transactions)
      - GOOGLE_APPLICATION_CREDENTIALS (optional; path to service account json)
        If not set, defaults to "credentials.json" in the current working dir.

    Worksheets used:
      - Users sheet:         "users"
      - Transactions sheet:  "transactions"
    """

    USERS_HEADERS = [
    "user_id",
    "username",
    "email",
    "password_hash",
    "opening_balance",
    "current_balance",
    "created_at",
    "updated_at",
    ]   


    TX_HEADERS = [
        "id",
        "user_id",
        "date",
        "description",
        "amount",
        "category",
        "transaction_type",      # "income" or "expense"
        "opening_balance",
        "closing_balance",
    ]

    def __init__(self):
        self.client = self._get_client()
        self.users_sheet_id = os.getenv("USERS_SHEET_ID", "").strip()
        self.transactions_sheet_id = os.getenv("TRANSACTIONS_SHEET_ID", "").strip()

        # Fallback titles if IDs aren't provided
        self.users_sheet_title = os.getenv("USERS_SHEET_TITLE", "BudgetBuddy-Users").strip()
        self.transactions_sheet_title = os.getenv("TRANSACTIONS_SHEET_TITLE", "BudgetBuddy-Transactions").strip()

        self.users_spreadsheet = None
        self.tx_spreadsheet = None
        self.users_ws = None
        self.tx_ws = None

    # ---------- Client / initialization ----------

    def _get_client(self):
        """Create a gspread client using either Streamlit secrets or a local json file."""
        # 1) Streamlit secrets (optional; DO NOT crash if secrets.toml missing)
        try:
            secrets = st.secrets  # may raise StreamlitSecretNotFoundError on access
            if isinstance(secrets, dict) and "gcp_service_account" in secrets:
                creds_dict = dict(secrets["gcp_service_account"])
                return gspread.service_account_from_dict(creds_dict)
        except Exception:
            pass

        # 2) File-based creds (local dev)
        creds_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "credentials.json").strip()
        if not creds_path or not os.path.exists(creds_path):
            raise RuntimeError(
                "Google credentials not found. Put your service account json at "
                f"'{creds_path}' or set GOOGLE_APPLICATION_CREDENTIALS to the correct path "
                "or configure Streamlit secrets."
            )

        scope = [
            "https://spreadsheets.google.com/feeds",
            "https://www.googleapis.com/auth/spreadsheets",
            "https://www.googleapis.com/auth/drive.file",
            "https://www.googleapis.com/auth/drive",
        ]
        creds = ServiceAccountCredentials.from_json_keyfile_name(creds_path, scope)
        return gspread.authorize(creds)

    def initialize(self):
        """Ensure spreadsheets + worksheets + headers exist."""
        # Open/create Users spreadsheet
        if self.users_sheet_id:
            self.users_spreadsheet = self.client.open_by_key(self.users_sheet_id)
        else:
            self.users_spreadsheet = self._open_or_create_by_title(self.users_sheet_title)

        # Open/create Transactions spreadsheet
        if self.transactions_sheet_id:
            self.tx_spreadsheet = self.client.open_by_key(self.transactions_sheet_id)
        else:
            self.tx_spreadsheet = self._open_or_create_by_title(self.transactions_sheet_title)

        # Worksheets
        self.users_ws = self._get_or_create_worksheet(self.users_spreadsheet, "users", rows=100, cols=max(12, len(self.USERS_HEADERS)))
        self.tx_ws = self._get_or_create_worksheet(self.tx_spreadsheet, "transactions", rows=500, cols=max(15, len(self.TX_HEADERS)))

        # Headers (migration-safe)
        self._ensure_headers(self.users_ws, self.USERS_HEADERS, default_for_missing="0")
        self._ensure_headers(self.tx_ws, self.TX_HEADERS, default_for_missing="")

    def _open_or_create_by_title(self, title: str):
        try:
            return self.client.open(title)
        except Exception:
            # create requires Drive scope
            return self.client.create(title)

    def _get_or_create_worksheet(self, spreadsheet, title: str, rows: int = 100, cols: int = 20):
        try:
            return spreadsheet.worksheet(title)
        except Exception:
            return spreadsheet.add_worksheet(title=title, rows=str(rows), cols=str(cols))

    def _ensure_headers(self, ws, desired_headers, default_for_missing=""):
        """Ensure header row includes desired_headers (append missing at end).
        If columns are added, existing rows get default values in the new columns.
        """
        values = ws.get_all_values()
        if not values:
            ws.update("A1", [desired_headers])
            return

        current_headers = values[0]
        missing = [h for h in desired_headers if h not in current_headers]

        if not missing:
            # Still normalize header order (optional): leave as-is to avoid breaking existing sheets.
            return

        # Append missing headers at the end
        new_headers = current_headers + missing

        # Ensure enough cols
        needed_cols = len(new_headers)
        if len(current_headers) < needed_cols:
            ws.add_cols(needed_cols - len(current_headers))

        ws.update("A1", [new_headers])

        # Fill defaults for existing rows in new columns
        n_existing_rows = max(0, len(values) - 1)
        if n_existing_rows == 0:
            return

        # Range for the newly added columns (rows 2..n)
        start_col = len(current_headers) + 1
        end_col = len(new_headers)
        # Build a 2D list: n_rows x n_new_cols
        fill = [[default_for_missing] * (end_col - start_col + 1) for _ in range(n_existing_rows)]
        start_a1 = gspread.utils.rowcol_to_a1(2, start_col)
        end_a1 = gspread.utils.rowcol_to_a1(n_existing_rows + 1, end_col)
        ws.update(f"{start_a1}:{end_a1}", fill)

    # ---------- Users ----------

    def _append_row_by_headers(self, ws, data: dict):
        """Append a row matching the sheet's current header order."""
        headers = ws.row_values(1)
        row = [""] * len(headers)
        for key, value in data.items():
            if key in headers:
                row[headers.index(key)] = value
        ws.append_row(row, value_input_option="USER_ENTERED")


    def add_user(self, username: str, password_hash: str, email: str, opening_balance: float = 0.0) -> str:
        self.initialize_if_needed()

        users = self.users_ws.get_all_records()
        next_id = str(len(users) + 1)

        ob = float(opening_balance or 0.0)
        now = datetime.utcnow().isoformat(timespec="seconds")

        self._append_row_by_headers(self.users_ws, {
            "user_id": next_id,
            "username": username,
            "email": email,
            "password_hash": password_hash,
            "opening_balance": f"{ob:.2f}",
            "current_balance": f"{ob:.2f}",
            "created_at": now,
            "updated_at": now,
        })

        return next_id

   

    def get_user(self, username: str):
        """Lookup a user by username."""
        self.initialize_if_needed()
        for row in self.users_ws.get_all_records():
            if str(row.get("username", "")).strip() == str(username).strip():
                return row
        return None

    def get_user_by_id(self, user_id: str):
        """Lookup a user by user_id."""
        self.initialize_if_needed()
        uid = str(user_id).strip()
        for row in self.users_ws.get_all_records():
            if str(row.get("user_id", "")).strip() == uid:
                return row
        return None

    def update_user_opening_balance(self, user_id: str, opening_balance: float):
        """One-time admin/manual use: update opening + current balance together."""
        self.initialize_if_needed()
        uid = str(user_id).strip()
        ob = float(opening_balance or 0.0)

        all_vals = self.users_ws.get_all_values()
        if not all_vals:
            return

        headers = all_vals[0]
        try:
            uid_col = headers.index("user_id") + 1
            ob_col = headers.index("opening_balance") + 1
            cb_col = headers.index("current_balance") + 1
            upd_col = headers.index("updated_at") + 1
        except ValueError:
            return

        for r_i, row in enumerate(all_vals[1:], start=2):
            if len(row) >= uid_col and str(row[uid_col - 1]).strip() == uid:
                now = datetime.utcnow().isoformat(timespec="seconds")
                self.users_ws.update_cell(r_i, ob_col, f"{ob:.2f}")
                self.users_ws.update_cell(r_i, cb_col, f"{ob:.2f}")
                self.users_ws.update_cell(r_i, upd_col, now)
                return

    def _set_user_current_balance(self, user_id: str, new_balance: float):
        self.initialize_if_needed()
        uid = str(user_id).strip()
        nb = float(new_balance)

        all_vals = self.users_ws.get_all_values()
        if not all_vals:
            return

        headers = all_vals[0]
        try:
            uid_col = headers.index("user_id") + 1
            cb_col = headers.index("current_balance") + 1
            upd_col = headers.index("updated_at") + 1
        except ValueError:
            return

        for r_i, row in enumerate(all_vals[1:], start=2):
            if len(row) >= uid_col and str(row[uid_col - 1]).strip() == uid:
                now = datetime.utcnow().isoformat(timespec="seconds")
                self.users_ws.update_cell(r_i, cb_col, f"{nb:.2f}")
                self.users_ws.update_cell(r_i, upd_col, now)
                return

    # ---------- Transactions ----------

    def add_transaction(self, user_id: str, date: str, description: str, amount: float, category: str, transaction_type: str) -> str:
        self.initialize_if_needed()

        uid = str(user_id).strip()
        amt = float(amount or 0.0)
        ttype = str(transaction_type or "").strip().lower()
        signed = amt if ttype in ("income", "credit", "cr") else -amt

        opening = self._get_latest_closing_balance(uid)
        if opening is None:
            u = self.get_user_by_id(uid) or {}
            opening = float(u.get("opening_balance", 0) or 0)

        closing = float(opening) + float(signed)

        tx_records = self.tx_ws.get_all_records()
        next_id = str(len(tx_records) + 1)

        self._append_row_by_headers(self.tx_ws, {
            "id": next_id,
            "user_id": uid,
            "date": str(date),  # already YYYY-MM-DD from UI
            "description": description,
            "amount": f"{amt:.2f}",
            "category": category,
            "transaction_type": "income" if signed >= 0 else "expense",
            "opening_balance": f"{opening:.2f}",
            "closing_balance": f"{closing:.2f}",
        })

        self._set_user_current_balance(uid, closing)
        return next_id


    def _get_latest_closing_balance(self, user_id: str):
        """Return latest closing_balance for user or None."""
        self.initialize_if_needed()
        uid = str(user_id).strip()
        rows = self.tx_ws.get_all_records()
        # If sheet is large, optimize later; fine for small/medium use.
        user_rows = [r for r in rows if str(r.get("user_id", "")).strip() == uid]
        if not user_rows:
            return None

        # Use max transaction id as 'latest'
        def _id(r):
            try:
                return int(r.get("id", 0))
            except Exception:
                return 0

        latest = max(user_rows, key=_id)
        try:
            return float(latest.get("closing_balance", 0) or 0)
        except Exception:
            return None

    def get_user_transactions(self, user_id: str) -> pd.DataFrame:
        """Return a pandas DataFrame of transactions for a user."""
        self.initialize_if_needed()
        uid = str(user_id).strip()

        rows = self.tx_ws.get_all_records()
        rows = [r for r in rows if str(r.get("user_id", "")).strip() == uid]

        df = pd.DataFrame(rows)
        if df.empty:
            return df

        # normalize columns
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")

        # numeric
        for c in ("amount", "opening_balance", "closing_balance"):
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")

        return df.sort_values("date") if "date" in df.columns else df

    # ---------- Utilities ----------

    def initialize_if_needed(self):
        if self.users_ws is None or self.tx_ws is None:
            self.initialize()
