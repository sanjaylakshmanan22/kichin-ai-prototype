
import os
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")

if not SARVAM_API_KEY:
    try:
        SARVAM_API_KEY = st.secrets["SARVAM_API_KEY"]
    except (KeyError, FileNotFoundError):
        SARVAM_API_KEY = None

CHAT_MODEL = "sarvam-105b-conversations"
STT_MODEL = "saaras:v4"
TTS_MODEL = "bulbul:v4-flash"

TTS_SPEAKER = "shubh_enhi_ads"
TTS_LANGUAGE = "en-IN"
