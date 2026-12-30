"""Streamlit Community Cloud entry point for the full ChurnSense app.

The complete multipage application lives in app/streamlit_app.py.
This root entry point keeps the default Streamlit Cloud deployment target
simple: streamlit run app.py.
"""
from app import streamlit_app  # noqa: F401
