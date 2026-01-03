#!/usr/bin/env python3
import os
import re
from datetime import datetime, date, timedelta

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import os
from dotenv import load_dotenv
from pathlib import Path

load_dotenv(dotenv_path=Path(__file__).with_name(".env"))


from langchain_groq import ChatGroq

groq_key = os.getenv("GROQ_API_KEY")
if not groq_key:
    st.error("GROQ_API_KEY not found. Check .env location or environment.")
    st.stop()

llm = ChatGroq(
    api_key=groq_key,   
    model_name="llama-3.3-70b-versatile",
    temperature=0.2,
    max_tokens=600,
)



# Auth + DB
from auth import login_ui, signup_ui
from sheets_db import SheetsDB

# ─────────────────────────────────────────────────────────────
# Streamlit config
# ─────────────────────────────────────────────────────────────
st.set_page_config(page_title="ArthAI", layout="wide", initial_sidebar_state="expanded")
load_dotenv()

# ─────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.user_id = None
    st.session_state.username = None

if "demo_mode" not in st.session_state:
    st.session_state.demo_mode = False  # set True manually if you want to use local CSV

# ─────────────────────────────────────────────────────────────
# DB
# ─────────────────────────────────────────────────────────────
@st.cache_resource
def get_db():
    db = SheetsDB()
    db.initialize()
    return db

db = get_db()

# ─────────────────────────────────────────────────────────────
# Data utilities (signed amounts + stable ordering)
# ─────────────────────────────────────────────────────────────
def _id_sort_key(x) -> int:
    """Extract first integer found in an id-like value; fallback 0."""
    if pd.isna(x):
        return 0
    m = re.search(r"(\\d+)", str(x))
    return int(m.group(1)) if m else 0

def standardize_transactions_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Canonical columns used downstream:
      - transaction_id (int-like or string)
      - date (datetime64)
      - description (str)
      - category (str)
      - type ("income"|"expense")
      - amount (SIGNED float: +income, -expense)
      - balance_left (float)
    """
    if df is None:
        return pd.DataFrame()

    df = df.copy()

    # Common renames from Sheets schema
    rename_map = {
        "id": "transaction_id",
        "transactionId": "transaction_id",
        "transaction_type": "type",
        "category_description": "category",
    }
    df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns}, inplace=True)

    # Ensure required cols exist
    if "transaction_id" not in df.columns:
        df["transaction_id"] = df.index.astype(str)

    if "date" not in df.columns:
        df["date"] = pd.NaT
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])

    if "description" not in df.columns:
        df["description"] = ""
    df["description"] = df["description"].astype(str)

    if "category" not in df.columns:
        # if old schema had "category_description"
        if "category_description" in df.columns:
            df["category"] = df["category_description"].astype(str)
        else:
            df["category"] = "Uncategorized"
    df["category"] = df["category"].astype(str)

    # Normalize type to income/expense
    if "type" not in df.columns:
        df["type"] = "expense"
    df["type"] = df["type"].astype(str).str.lower().str.strip()
    df.loc[df["type"].isin(["debit", "dr"]), "type"] = "expense"
    df.loc[df["type"].isin(["credit", "cr"]), "type"] = "income"

    # Amount numeric (we'll sign it next)
    if "amount" not in df.columns:
        df["amount"] = 0.0
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0)

    # Force amount to signed based on type (sheet usually stores positive amounts)
    df["amount"] = df["amount"].abs()
    df.loc[df["type"] == "expense", "amount"] *= -1.0

    # Stable ordering within a day
    df["_id_sort"] = df["transaction_id"].apply(_id_sort_key)
    df = df.sort_values(["date", "_id_sort"]).reset_index(drop=True)

    return df.drop(columns=["_id_sort"], errors="ignore")

def calculate_balance_left(df: pd.DataFrame, initial_balance: float = 0.0) -> pd.DataFrame:
    """Add a running `balance_left` column.

    - If the sheet provides `closing_balance`, we use it as balance_left.
    - Otherwise we compute: balance_left = initial_balance + cumsum(amount)
      where `amount` is expected to already be signed (+income, -expense).
    """
    if df is None or df.empty:
        return df

    df = df.copy()

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"]).sort_values("date")

    if "closing_balance" in df.columns and df["closing_balance"].notna().any():
        df["closing_balance"] = pd.to_numeric(df["closing_balance"], errors="coerce")
        df["balance_left"] = df["closing_balance"]
        return df

    df["amount"] = pd.to_numeric(df.get("amount", 0.0), errors="coerce").fillna(0.0)
    df["balance_left"] = float(initial_balance or 0.0) + df["amount"].cumsum()
    return df

    df = df.copy()

    # Ensure sorting by date for a correct running balance
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"]).sort_values("date")

    # If balances are already stored in the sheet, use them
    if "closing_balance" in df.columns and df["closing_balance"].notna().any():
        df["closing_balance"] = pd.to_numeric(df["closing_balance"], errors="coerce")
        df["balance_left"] = df["closing_balance"]
        return df

    # Compute signed amounts from transaction_type
    df["amount"] = pd.to_numeric(df.get("amount", 0), errors="coerce").fillna(0.0).abs()
    ttype = df.get("transaction_type", "").astype(str).str.lower().str.strip()
    signed = pd.to_numeric(df["signed_amount"], errors="coerce").fillna(0.0) if "signed_amount" in df.columns else df["amount"].where(ttype.isin(["income","credit","cr"]), -df["amount"])

    df["balance_left"] = float(initial_balance or 0.0) + signed.cumsum()
    return df

@st.cache_data
def load_data(user_id: str | None, demo_mode: bool = False, initial_balance: float = 0.0) -> pd.DataFrame:
    if demo_mode:
        local = pd.read_csv("transactions_with_types.csv")
        local = standardize_transactions_df(local)
        return calculate_balance_left(local, initial_balance=initial_balance)

    if not st.session_state.get("logged_in", False) or not user_id:
        return pd.DataFrame()

    df = db.get_user_transactions(user_id)
    if df is None or len(df) == 0:
        return pd.DataFrame()

    df = standardize_transactions_df(df)
    df = calculate_balance_left(df, initial_balance=initial_balance)
    return df

# ─────────────────────────────────────────────────────────────
# Finance helpers (fixed)
# ─────────────────────────────────────────────────────────────
class FinanceTools:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.df["date"] = pd.to_datetime(self.df["date"], errors="coerce")
        self.df = self.df.dropna(subset=["date"])

    def balance_as_of(self, d: date) -> float | None:
        """Balance at end of day d (after all txns on that date)."""
        upto = self.df[self.df["date"].dt.date <= d]
        if upto.empty:
            return None
        return float(upto.sort_values(["date"]).iloc[-1]["balance_left"])

    def analyze_spending(self, d_str: str) -> str:
        try:
            d = pd.to_datetime(d_str).date()
        except Exception:
            return "Invalid date."

        day = self.df[self.df["date"].dt.date == d]
        if day.empty:
            bal = self.balance_as_of(d)
            if bal is None:
                return f"On {d}, you had no transactions."
            return f"On {d}, you had no transactions. Balance at end of day: ₹{bal:,.2f}"

        income = day.loc[day["amount"] > 0, "amount"].sum()
        spent = -day.loc[day["amount"] < 0, "amount"].sum()
        net = day["amount"].sum()
        bal = self.balance_as_of(d)

        bal_txt = f"₹{bal:,.2f}" if bal is not None else "N/A"
        return (
            f"On {d}, you had {len(day)} transactions. "
            f"Income: ₹{income:,.2f}, Spending: ₹{spent:,.2f}, Net: ₹{net:,.2f}. "
            f"Balance at end of day: {bal_txt}"
        )

    def analyze_trends(self, start_str: str, end_str: str) -> str:
        try:
            start = pd.to_datetime(start_str).date()
            end = pd.to_datetime(end_str).date()
        except Exception:
            return "Invalid date range."

        if start > end:
            start, end = end, start

        period = self.df[(self.df["date"].dt.date >= start) & (self.df["date"].dt.date <= end)]
        if period.empty:
            return f"No transactions found between {start} and {end}."

        income = period.loc[period["amount"] > 0, "amount"].sum()
        spent = -period.loc[period["amount"] < 0, "amount"].sum()
        net = period["amount"].sum()
        avg_abs = period["amount"].abs().mean()

        end_bal = self.balance_as_of(end)
        end_txt = f"₹{end_bal:,.2f}" if end_bal is not None else "N/A"

        return (
            f"Between {start} and {end}, you had {len(period)} transactions. "
            f"Income: ₹{income:,.2f}, Spending: ₹{spent:,.2f}, Net: ₹{net:,.2f}. "
            f"Avg transaction (abs): ₹{avg_abs:,.2f}. "
            f"Balance at end of period: {end_txt}"
        )

# ─────────────────────────────────────────────────────────────
# UI pieces
# ─────────────────────────────────────────────────────────────
def add_transaction_form():
    st.subheader("➕ Add transaction")

    tx_date = st.date_input("Date", value=datetime.now().date())
    description = st.text_input("Description")
    amount = st.number_input("Amount", min_value=0.01, step=0.01, format="%.2f")
    category = st.selectbox(
        "Category",
        ["Food", "Transport", "Housing", "Utilities", "Entertainment", "Shopping",
         "Healthcare", "Education", "Travel", "Salary", "Investment", "Other"]
    )
    tx_type = st.selectbox("Type", ["expense", "income"])

    if st.button("Add", type="primary"):
        if not description:
            st.warning("Please enter a description.")
            return

        if st.session_state.demo_mode:
            st.warning("Demo mode uses local CSV. Add-to-sheet disabled.")
            return

        try:
            db.add_transaction(
                st.session_state.user_id,
                tx_date.strftime("%Y-%m-%d"),
                description,
                float(amount),
                category,
                tx_type
            )
            st.success("Transaction added.")
            st.cache_data.clear()
            st.rerun()
        except Exception as e:
            st.error(f"Failed to add transaction: {e}")

def transactions_table(df: pd.DataFrame):
    st.subheader("📄 Transactions")

    c1, c2, c3 = st.columns(3)
    min_d = df["date"].min().date()
    max_d = df["date"].max().date()

    with c1:
        from_d = st.date_input("From", value=min_d, min_value=min_d, max_value=max_d, key="tx_from")
    with c2:
        to_d = st.date_input("To", value=max_d, min_value=min_d, max_value=max_d, key="tx_to")
    with c3:
        cats = ["All"] + sorted(df["category"].dropna().unique().tolist())
        cat = st.selectbox("Category", cats, key="tx_cat")

    view = df[(df["date"].dt.date >= from_d) & (df["date"].dt.date <= to_d)].copy()
    if cat != "All":
        view = view[view["category"] == cat]

    view_disp = view[["transaction_id", "date", "description", "category", "type", "amount", "balance_left"]].copy()
    view_disp["date"] = view_disp["date"].dt.strftime("%Y-%m-%d")
    st.dataframe(
        view_disp.style.format({"amount": "₹{:,.2f}", "balance_left": "₹{:,.2f}"}),
        use_container_width=True,
        height=420
    )

    st.download_button(
        "Download CSV",
        data=view_disp.to_csv(index=False),
        file_name="transactions.csv",
        mime="text/csv"
    )

def overview(df: pd.DataFrame, ft: FinanceTools):
    st.subheader("📊 Overview")

    latest_date = df["date"].max().date()
    min_date = df["date"].min().date()

    current_balance = float(df.sort_values(["date"]).iloc[-1]["balance_left"])

    # last 7 days based on dataset (not wall-clock today)
    week_start = latest_date - timedelta(days=7)
    last_week = df[df["date"].dt.date >= week_start]
    weekly_net = last_week["amount"].sum()

    c1, c2, c3 = st.columns(3)
    c1.metric("Current balance", f"₹{current_balance:,.2f}")
    c2.metric("Last 7 days net", f"₹{weekly_net:,.2f}")
    c3.metric("Latest date", latest_date.strftime("%Y-%m-%d"))

    st.divider()

    col1, col2 = st.columns([1, 1])

    # ---- Daily selector ----
    with col1:
        # persistent default (only set once)
        if "ov_daily_date" not in st.session_state:
            st.session_state.ov_daily_date = latest_date

        selected_day = st.date_input(
            "Daily view date",
            value=st.session_state.ov_daily_date,
            min_value=min_date,
            max_value=latest_date,
            key="ov_daily_date_input",
        )
        st.session_state.ov_daily_date = selected_day  # persist choice

        st.info(ft.analyze_spending(str(selected_day)))

        day = df[df["date"].dt.date == selected_day]
        spend = day[day["amount"] < 0].copy()
        if not spend.empty:
            spend["spend_abs"] = -spend["amount"]
            fig = px.pie(spend, values="spend_abs", names="category",
                         title=f"Spending breakdown ({selected_day})")
            st.plotly_chart(fig, use_container_width=True)

    # ---- Trend selector ----
    with col2:
        st.caption("Trend range")

        if "ov_trend_start" not in st.session_state:
            st.session_state.ov_trend_start = max(min_date, latest_date - timedelta(days=14))
        if "ov_trend_end" not in st.session_state:
            st.session_state.ov_trend_end = latest_date

        start_d = st.date_input(
            "Start",
            value=st.session_state.ov_trend_start,
            min_value=min_date,
            max_value=latest_date,
            key="ov_trend_start_input",
        )
        end_d = st.date_input(
            "End",
            value=st.session_state.ov_trend_end,
            min_value=min_date,
            max_value=latest_date,
            key="ov_trend_end_input",
        )

        st.session_state.ov_trend_start = start_d
        st.session_state.ov_trend_end = end_d

        st.info(ft.analyze_trends(str(start_d), str(end_d)))

        period = df[(df["date"].dt.date >= min(start_d, end_d)) & (df["date"].dt.date <= max(start_d, end_d))].copy()
        if not period.empty:
            daily = period.groupby(period["date"].dt.date)["amount"].sum().reset_index()
            daily.columns = ["date", "net"]
            daily["date"] = pd.to_datetime(daily["date"])
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=daily["date"], y=daily["net"], mode="lines+markers", name="Net"))
            fig2.update_layout(title="Daily net (income - spending)", xaxis_title="Date", yaxis_title="Net (₹)")
            st.plotly_chart(fig2, use_container_width=True)

def assistant_stub(df: pd.DataFrame, llm):
    st.subheader("💬 Assistant")
    with st.form("assistant_form"):
        q = st.text_input("Ask:", placeholder="Example: How can I invest my current balance?")
        submitted = st.form_submit_button("Ask")

    if not submitted or not q:
        return

    df_sorted = df.sort_values(["date"])
    latest_date = df_sorted["date"].max().date()
    current_balance = float(df_sorted.iloc[-1]["balance_left"])

    start_30 = latest_date - timedelta(days=30)
    last_30 = df_sorted[df_sorted["date"].dt.date >= start_30].copy()

    income_30 = float(last_30.loc[last_30["amount"] > 0, "amount"].sum())
    spend_30 = float(-last_30.loc[last_30["amount"] < 0, "amount"].sum())
    net_30 = float(last_30["amount"].sum())

    # Optional: top spend categories (simple)
    spend_cat = last_30[last_30["amount"] < 0].copy()
    top_cats = ""
    if not spend_cat.empty and "category" in spend_cat.columns:
        spend_cat["spend_abs"] = -spend_cat["amount"]
        top = spend_cat.groupby("category")["spend_abs"].sum().sort_values(ascending=False).head(5)
        top_cats = "; ".join([f"{k}: {v:.2f}" for k, v in top.items()])

    context = f"""
You are a personal finance assistant.
User snapshot:
- Latest date in data: {latest_date}
- Current balance: {current_balance:.2f}
- Last 30 days income: {income_30:.2f}
- Last 30 days spending: {spend_30:.2f}
- Last 30 days net: {net_30:.2f}
- Top spending categories (last 30d): {top_cats or "N/A"}

Answer the user's question clearly and practically.
If the user asks about investing, suggest a simple, risk-aware plan.
If the user asks about spending, give insights and 2–3 actions.
Keep it concise (6–10 lines) unless asked otherwise. 
Answer in Rupees.
Question: {q}
"""

    # Call your model (ChatGroq / OpenAI etc.)
    try:
        ans = llm.invoke(context).content.strip()
    except Exception as e:
        ans = f"Assistant error: {e}"

    st.text_area("Answer", ans, height=220)

# ─────────────────────────────────────────────────────────────
# App
# ─────────────────────────────────────────────────────────────
col_title, col_logo = st.columns([6, 2])

with col_title:
    st.markdown(
        "<h1 style='margin-top: 10px;'>Arth AI</h1>",
        unsafe_allow_html=True
    )

with col_logo:
    st.image(
        "logo.png",
        width=400   #  increase width → height grows automatically
    )
# Auth gate
if not st.session_state.logged_in:
    left, right = st.columns(2)
    with left:
        st.subheader("Login")
        if login_ui(db=db):
            st.rerun()
    with right:
        st.subheader("Sign up")
        if signup_ui(db=db):
            st.success("")

    st.stop()

# Sidebar
st.sidebar.success(f"Welcome, {st.session_state.username}!")
if st.sidebar.button("Logout"):
    st.session_state.logged_in = False
    st.session_state.user_id = None
    st.session_state.username = None
    st.rerun()

with st.sidebar.expander("➕ Add transaction", expanded=False):
    add_transaction_form()



# Load data
# Sidebar settings
st.sidebar.header("Settings")
st.sidebar.write(f"Opening balance: ₹{float(st.session_state.get('opening_balance', 0.0) or 0.0):.2f}")

df = load_data(
    st.session_state.user_id,
    st.session_state.demo_mode,
    initial_balance=float(st.session_state.get("opening_balance", 0.0) or 0.0),
)

if df.empty:
    st.info("No transactions yet. Add one from the sidebar.")
    st.stop()

finance_tools = FinanceTools(df)
tab1, tab2, tab3 = st.tabs(["Overview", "Transactions", "Assistant"])

with tab1:
    overview(df, finance_tools)

with tab2:
    transactions_table(df)

with tab3:
    assistant_stub(df, llm)

