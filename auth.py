
import streamlit as st
import hashlib


def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def login_ui(db=None):
    """Login form.
    Expects a db object with method get_user(username).
    """
    username = st.text_input("Username", key="login_username")
    password = st.text_input("Password", type="password", key="login_password")

    if st.button("Login"):
        if not username or not password:
            st.error("Please enter username and password.")
            return False

        if db is None:
            st.error("Database is not configured.")
            return False

        user = db.get_user(username)
        if not user:
            st.error("User not found.")
            return False

        if user.get("password_hash") != hash_password(password):
            st.error("Invalid credentials.")
            return False

        st.session_state.logged_in = True
        st.session_state.user_id = str(user.get("user_id"))
        st.session_state.username = str(user.get("username"))

        # Store balances for downstream calculations (fallback to 0)
        try:
            st.session_state.opening_balance = float(user.get("opening_balance", 0) or 0)
        except Exception:
            st.session_state.opening_balance = 0.0

        try:
            st.session_state.current_balance = float(user.get("current_balance", st.session_state.opening_balance) or 0)
        except Exception:
            st.session_state.current_balance = st.session_state.opening_balance

        st.success("Logged in successfully!")
        return True

    return False


def signup_ui(db=None):
    """Signup form.
    Expects a db object with method add_user(username, password_hash, email, opening_balance).
    """
    username = st.text_input("Choose a username", key="signup_username")
    email = st.text_input("Email", key="signup_email")
    password = st.text_input("Choose a password", type="password", key="signup_password")
    opening_balance = st.number_input("Opening balance (optional)", min_value=0.0, step=1.0, value=0.0, key="signup_opening_balance")

    if st.button("Sign Up"):
        if not username or not email or not password:
            st.error("Please fill in username, email, and password.")
            return False

        if db is None:
            st.error("Database is not configured.")
            return False

        # Prevent duplicates
        if db.get_user(username):
            st.error("Username already exists. Please choose another.")
            return False

        user_id = db.add_user(
            username=username,
            password_hash=hash_password(password),
            email=email,
            opening_balance=float(opening_balance or 0.0),
        )
        st.success("Account created! Please log in.")
        return True

    return False
