import difflib
import html
import inspect
import io
import json
import os
import re
import shutil
import sqlite3
import tempfile
import uuid
import wave
from datetime import datetime
from decimal import Decimal, InvalidOperation

import cv2
import numpy as np
import pandas as pd
import pytesseract
import streamlit as st
from PIL import Image, UnidentifiedImageError

import src.config as config_module
import src.database as db_module
from src.config import DEFAULT_PROVIDER
from src.database import (
    build_history_context,
    clear_cache,
    compute_cache_key,
    delete_session,
    ensure_session,
    get_analytics_summary,
    get_cached_response,
    get_session_messages,
    init_db,
    list_sessions,
    save_message,
    set_cached_response,
)
from src.extractor import extract_structured_data
from src.image_utils import validate_and_prepare_image
from src.ocr_verifier import run_ocr, verify_with_ocr
from src.providers import get_provider
from src.vision_tools import (
    assess_image_quality,
    check_field_in_ocr,
    compare_ocr_texts,
    dataframe_to_excel_bytes,
    draw_verification_boxes,
    enhance_contrast_clahe,
    mask_sensitive_info,
    pdf_bytes_to_images,
    rotate_image_90,
)

init_db()

UPLOADS_ROOT = os.path.join("data", "uploads")
os.makedirs(UPLOADS_ROOT, exist_ok=True)
MAX_PDF_PAGES = 6

st.set_page_config(
    page_title="ÇokModlu AI • AI Analiz Stüdyosu",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- YÜKSEK KONTRASTLI, FERAH VE HİZALI STÜDYO CSS ---
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        font-size: 15px;
    }

    [data-testid="stElementContainer"]:has(style),
    .element-container:has(style) {
        position: fixed !important;
        width: 0 !important;
        height: 0 !important;
        margin: 0 !important;
        padding: 0 !important;
        overflow: hidden !important;
        pointer-events: none !important;
    }

    [data-testid="InputInstructions"] {
        display: none !important;
    }

    header[data-testid="stHeader"] {
        background: transparent !important;
        pointer-events: none !important;
        height: 0px !important;
        min-height: 0px !important;
        overflow: visible !important;
        z-index: 999 !important;
    }
    [data-testid="stToolbar"] {
        background: transparent !important;
        pointer-events: none !important;
        padding: 0 !important;
        margin: 0 !important;
    }
    [data-testid="stToolbarActions"],
    [data-testid="stHeaderActionElements"],
    [data-testid="stAppDeployButton"],
    [data-testid="stMainMenu"],
    #MainMenu,
    [data-testid="stDecoration"] {
        display: none !important;
    }

    .stApp {
        background-color: #0B0F17;
        color: #E5E7EB;
    }

    body .stApp div[data-testid="stMainBlockContainer"],
    body .stApp .block-container {
        max-width: 100% !important;
        padding-top: 1.05rem !important;
        padding-bottom: 2.2rem !important;
        padding-left: 2.0rem !important;
        padding-right: 2.0rem !important;
    }

    /* --- SOL KENAR ÇUBUĞU --- */
    section[data-testid="stSidebar"] {
        background-color: #0E131E;
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }
    section[data-testid="stSidebar"][aria-expanded="true"] {
        width: 300px !important;
        min-width: 300px !important;
    }
    section[data-testid="stSidebar"][aria-expanded="false"] {
        width: 0px !important;
        min-width: 0px !important;
        max-width: 0px !important;
        border-right: none !important;
        overflow: hidden !important;
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
        position: relative !important;
        display: flex !important;
        flex-direction: column !important;
        height: 100vh !important;
        padding-top: 0 !important;
        overflow-y: auto !important;
    }

    section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {
        position: absolute !important;
        top: 1.15rem !important;
        right: 0.7rem !important;
        left: auto !important;
        width: auto !important;
        height: auto !important;
        min-height: 0 !important;
        padding: 0 !important;
        margin: 0 !important;
        z-index: 60 !important;
        display: flex !important;
        visibility: visible !important;
        opacity: 1 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stLogoSpacer"] {
        display: none !important;
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"],
    section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button,
    section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] button {
        background: rgba(255, 255, 255, 0.04) !important;
        border: 1px solid rgba(255, 255, 255, 0.14) !important;
        color: #E2E8F0 !important;
        border-radius: 8px !important;
        width: 32px !important;
        height: 32px !important;
        min-height: 32px !important;
        padding: 0 !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        visibility: visible !important;
        opacity: 1 !important;
        transition: all 0.15s ease !important;
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button:hover,
    section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] button:hover {
        background: rgba(16, 185, 129, 0.16) !important;
        border-color: rgba(16, 185, 129, 0.50) !important;
        color: #FFFFFF !important;
    }

    .stApp:has(section[data-testid="stSidebar"][aria-expanded="true"]) [data-testid="stExpandSidebarButton"],
    .stApp:has(section[data-testid="stSidebar"][aria-expanded="true"]) [data-testid="stSidebarCollapsedControl"] {
        display: none !important;
    }
    button[data-testid="stExpandSidebarButton"],
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="collapsedControl"] {
        position: fixed !important;
        top: 1.15rem !important;
        left: 0.85rem !important;
        z-index: 1000 !important;
        pointer-events: auto !important;
        visibility: visible !important;
        opacity: 1 !important;
    }
    button[data-testid="stExpandSidebarButton"],
    [data-testid="stExpandSidebarButton"] button,
    [data-testid="stSidebarCollapsedControl"] button,
    [data-testid="collapsedControl"] button {
        background: #131B29 !important;
        border: 1px solid rgba(255, 255, 255, 0.18) !important;
        color: #F1F5F9 !important;
        border-radius: 9px !important;
        width: 32px !important;
        height: 32px !important;
        min-height: 32px !important;
        padding: 0 !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        transition: all 0.15s ease !important;
    }
    button[data-testid="stExpandSidebarButton"]:hover,
    [data-testid="stExpandSidebarButton"] button:hover,
    [data-testid="stSidebarCollapsedControl"] button:hover,
    [data-testid="collapsedControl"] button:hover {
        background: rgba(16, 185, 129, 0.18) !important;
        border-color: rgba(16, 185, 129, 0.55) !important;
        color: #6EE7B7 !important;
    }

    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
        flex: 1 1 auto !important;
        display: flex !important;
        flex-direction: column !important;
        padding: 1.0rem 0.7rem 0.85rem 0.7rem !important;
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] > div,
    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"],
    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] > div > div > [data-testid="stVerticalBlock"] {
        flex: 1 1 auto !important;
        display: flex !important;
        flex-direction: column !important;
        min-height: 100% !important;
    }

    .brand-wrap {
        display: flex;
        align-items: center;
        gap: 11px;
        margin: 0 0 1.15rem 0;
        padding: 0 2.55rem 0 2px;
        min-height: 38px;
    }
    .brand-wrap svg { flex-shrink: 0; }
    .brand-text { display: flex; flex-direction: column; justify-content: center; min-width: 0; }
    .brand-title { font-size: 20.5px; font-weight: 700; color: #FFFFFF; letter-spacing: -0.02em; line-height: 1.15; white-space: nowrap; }
    .brand-sub { font-size: 12.5px; font-weight: 500; color: #94A3B8; margin-top: 2px; line-height: 1.2; white-space: nowrap; }

    .sidebar-section-label {
        font-size: 11.5px;
        font-weight: 600;
        letter-spacing: 0.08em;
        color: #A8B3C5;
        text-transform: uppercase;
        margin: 1.1rem 0 0.45rem 4px;
    }

    .st-key-sidebar_search input {
        background-color: rgba(255, 255, 255, 0.045) !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
        border-radius: 9px !important;
        font-size: 13px !important;
        color: #E2E8F0 !important;
        padding: 0.42rem 0.7rem !important;
        min-height: 36px !important;
    }
    .st-key-sidebar_search input:focus {
        border-color: rgba(16, 185, 129, 0.55) !important;
    }

    .st-key-new_chat_wrap button {
        background: rgba(16, 185, 129, 0.14) !important;
        border: 1px solid rgba(16, 185, 129, 0.48) !important;
        color: #A7F3D0 !important;
        border-radius: 10px !important;
        font-size: 14.5px !important;
        font-weight: 500 !important;
        padding: 0.52rem 1rem !important;
        min-height: 42px !important;
        transition: all 0.16s ease !important;
    }
    .st-key-new_chat_wrap button p, .st-key-new_chat_wrap button span { color: #A7F3D0 !important; }
    .st-key-new_chat_wrap button:hover { background: rgba(16, 185, 129, 0.24) !important; border-color: #10B981 !important; color: #FFFFFF !important; }
    .st-key-new_chat_wrap button:hover p { color: #FFFFFF !important; }

    section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] > .st-key-session_list,
    section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"]:has(.st-key-session_list) {
        flex: 0 0 auto !important;
        width: 100% !important;
    }
    .st-key-session_list [data-testid="stHorizontalBlock"] { gap: 0.15rem !important; align-items: center !important; }
    .st-key-session_list [data-testid="stColumn"]:first-child,
    .st-key-session_list [data-testid="column"]:first-child,
    .st-key-session_list [data-testid="stColumn"]:last-child,
    .st-key-session_list [data-testid="column"]:last-child { padding-left: 0 !important; padding-right: 0 !important; }
    .st-key-session_list [data-testid="stColumn"]:first-child button,
    .st-key-session_list [data-testid="column"]:first-child button {
        background: transparent !important;
        border: 1px solid transparent !important;
        border-left: 2.5px solid transparent !important;
        color: #CBD5E1 !important;
        border-radius: 8px !important;
        font-size: 13.5px !important;
        font-weight: 400 !important;
        width: 100% !important;
        display: flex !important;
        justify-content: flex-start !important;
        text-align: left !important;
        padding: 0.42rem 0.45rem 0.42rem 0.65rem !important;
        min-height: 35px !important;
        opacity: 1 !important;
    }
    .st-key-session_list [data-testid="stColumn"]:first-child button > div,
    .st-key-session_list [data-testid="column"]:first-child button > div,
    .st-key-session_list [data-testid="stColumn"]:first-child [data-testid="stMarkdownContainer"],
    .st-key-session_list [data-testid="column"]:first-child [data-testid="stMarkdownContainer"] {
        width: 100% !important; text-align: left !important; overflow: hidden !important;
    }
    .st-key-session_list [data-testid="stColumn"]:first-child button p,
    .st-key-session_list [data-testid="column"]:first-child button p {
        width: 100% !important; text-align: left !important; color: #CBD5E1 !important; opacity: 1 !important;
        overflow: hidden !important; text-overflow: ellipsis !important; white-space: nowrap !important; margin: 0 !important;
    }
    .st-key-session_list [data-testid="stColumn"]:first-child button:hover,
    .st-key-session_list [data-testid="column"]:first-child button:hover { background: rgba(255, 255, 255, 0.06) !important; }
    .st-key-session_list [data-testid="stColumn"]:first-child button:hover p { color: #FFFFFF !important; }
    .st-key-session_list [data-testid="stColumn"]:first-child button[kind="primary"],
    .st-key-session_list [data-testid="column"]:first-child button[kind="primary"] {
        background: rgba(16, 185, 129, 0.14) !important; border-left: 2.5px solid #10B981 !important; font-weight: 600 !important;
    }
    .st-key-session_list [data-testid="stColumn"]:first-child button[kind="primary"] p { color: #FFFFFF !important; }

    .st-key-session_list [data-testid="stColumn"]:last-child button,
    .st-key-session_list [data-testid="column"]:last-child button {
        background: transparent !important; border: none !important; border-radius: 7px !important;
        justify-content: center !important; opacity: 0.65 !important; padding: 0.2rem !important; min-height: 30px !important;
    }
    .st-key-session_list [data-testid="stColumn"]:last-child button p { color: #94A3B8 !important; font-size: 16px !important; margin: 0 !important; }
    .st-key-session_list [data-testid="stColumn"]:last-child button:hover { opacity: 1 !important; background: rgba(239, 68, 68, 0.16) !important; }
    .st-key-session_list [data-testid="stColumn"]:last-child button:hover p { color: #FCA5A5 !important; }

    section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] > .st-key-sidebar_settings,
    section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"]:has(.st-key-sidebar_settings),
    section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] > [data-testid="element-container"]:has(.st-key-sidebar_settings) {
        margin-top: auto !important;
        flex-shrink: 0 !important;
        position: sticky !important;
        bottom: 0 !important;
        background-color: #0E131E !important;
        border-top: 1px solid rgba(255, 255, 255, 0.08) !important;
        padding-top: 0.85rem !important;
        padding-bottom: 0.2rem !important;
        z-index: 20 !important;
    }
    .st-key-sidebar_settings [data-testid="stPopover"] button {
        background: rgba(255, 255, 255, 0.04) !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
        color: #E2E8F0 !important;
        border-radius: 10px !important;
        font-size: 14px !important;
        font-weight: 500 !important;
        min-height: 40px !important;
        justify-content: flex-start !important;
        padding-left: 0.85rem !important;
    }
    .st-key-sidebar_settings [data-testid="stPopover"] button p,
    .st-key-sidebar_settings [data-testid="stPopover"] button span { color: #E2E8F0 !important; }
    .st-key-sidebar_settings [data-testid="stPopover"] button:hover { border-color: rgba(16, 185, 129, 0.48) !important; color: #FFFFFF !important; }

    /* --- ÜST BAR --- */
    .st-key-topbar {
        position: relative !important;
        z-index: 50 !important;
        border-bottom: 1px solid rgba(255, 255, 255, 0.09);
        padding-left: 2.0rem !important;
        padding-bottom: 0.45rem;
        margin-bottom: 1.0rem;
    }
    body .stApp:has(section[data-testid="stSidebar"][aria-expanded="true"]) .st-key-topbar {
        padding-left: 0 !important;
    }

    .st-key-nav_studio button,
    .st-key-nav_batch button,
    .st-key-nav_reports button {
        background: transparent !important;
        border: none !important;
        border-bottom: 2px solid transparent !important;
        border-radius: 0 !important;
        color: #CBD5E1 !important;
        font-size: 15px !important;
        font-weight: 500 !important;
        padding: 0.42rem 0.65rem 0.62rem 0.1rem !important;
        min-height: 40px !important;
        box-shadow: none !important;
        opacity: 1 !important;
        white-space: nowrap !important;
        justify-content: flex-start !important;
    }
    .st-key-nav_studio button p, .st-key-nav_batch button p, .st-key-nav_reports button p { color: #CBD5E1 !important; opacity: 1 !important; }
    .st-key-nav_studio button:hover p, .st-key-nav_batch button:hover p, .st-key-nav_reports button:hover p { color: #FFFFFF !important; }
    .st-key-nav_studio button[kind="primary"], .st-key-nav_batch button[kind="primary"], .st-key-nav_reports button[kind="primary"] {
        font-weight: 600 !important; border-bottom: 2px solid #10B981 !important; background: transparent !important;
    }
    .st-key-nav_studio button[kind="primary"] p, .st-key-nav_batch button[kind="primary"] p, .st-key-nav_reports button[kind="primary"] p { color: #34D399 !important; }

    .st-key-provider_pill { display: flex !important; justify-content: flex-end !important; align-items: center !important; }
    .st-key-provider_pill [data-testid="stPopover"] { width: auto !important; display: inline-flex !important; }
    .st-key-provider_pill button[data-testid="stPopoverButton"],
    .st-key-provider_pill [data-testid="stPopover"] button {
        background: rgba(16, 185, 129, 0.11) !important; border: 1px solid rgba(16, 185, 129, 0.44) !important;
        color: #6EE7B7 !important; border-radius: 999px !important; font-size: 13.5px !important; font-weight: 500 !important;
        padding: 0.36rem 1.15rem !important; min-height: 36px !important; width: auto !important; cursor: pointer !important;
        white-space: nowrap !important; pointer-events: auto !important;
    }
    .st-key-provider_pill [data-testid="stPopover"] button p,
    .st-key-provider_pill [data-testid="stPopover"] button span { color: #6EE7B7 !important; }
    .st-key-provider_pill button[data-testid="stPopoverButton"]:hover,
    .st-key-provider_pill [data-testid="stPopover"] button:hover { background: rgba(16, 185, 129, 0.20) !important; border-color: #10B981 !important; }

    /* --- İLK AÇILIŞ --- */
    .st-key-hero_stage { max-width: 780px; margin: 10vh auto 0 auto; }
    .st-key-hero_stage [data-testid="stSpinner"] { justify-content: center !important; margin-top: 1.1rem !important; color: #6EE7B7 !important; }
    .hero-eyebrow {
        display: inline-block; font-size: 12px; font-weight: 600; letter-spacing: 0.10em;
        color: #6EE7B7; background: rgba(16, 185, 129, 0.12); border: 1px solid rgba(16, 185, 129, 0.34);
        border-radius: 999px; padding: 5px 14px; margin-bottom: 1.1rem;
    }
    .hero-eyebrow-muted { color: #CBD5E1; background: rgba(255, 255, 255, 0.05); border-color: rgba(255, 255, 255, 0.14); }
    .hero-title { font-size: 40px; font-weight: 700; color: #FFFFFF; letter-spacing: -0.025em; line-height: 1.18; margin: 0 0 0.7rem 0; text-align: center; }
    .hero-sub { font-size: 16px; line-height: 1.6; color: #CBD5E1; margin: 0 auto 2rem auto; max-width: 580px; text-align: center; }
    .hero-center { text-align: center; }

    .st-key-hero_controls [data-testid="stPills"] { margin-bottom: 0 !important; }
    .st-key-hero_controls [data-testid="stButtonGroup"] button { font-size: 13.5px !important; min-height: 36px !important; height: 36px !important; color: #CBD5E1 !important; border-color: rgba(255, 255, 255, 0.14) !important; }
    .st-key-hero_cam_wrap [data-testid="stPopover"] button,
    .st-key-hero_aud_wrap [data-testid="stPopover"] button {
        background: rgba(255, 255, 255, 0.03) !important; border: 1px solid rgba(255, 255, 255, 0.14) !important;
        color: #E2E8F0 !important; border-radius: 999px !important; font-size: 13.5px !important;
        padding: 0 1rem !important; min-height: 36px !important; height: 36px !important; white-space: nowrap !important;
    }
    .st-key-hero_cam_wrap [data-testid="stPopover"] button p,
    .st-key-hero_cam_wrap [data-testid="stPopover"] button span,
    .st-key-hero_aud_wrap [data-testid="stPopover"] button p,
    .st-key-hero_aud_wrap [data-testid="stPopover"] button span { color: #E2E8F0 !important; }
    .st-key-hero_cam_wrap [data-testid="stPopover"] button:hover,
    .st-key-hero_aud_wrap [data-testid="stPopover"] button:hover { border-color: rgba(16, 185, 129, 0.50) !important; color: #6EE7B7 !important; }
    .hero-footnote { font-size: 13px; color: #94A3B8; text-align: center; margin-top: 0.9rem; }

    [data-testid="stFileUploaderDropzone"] {
        background-color: #101623 !important; border: 1.5px dashed rgba(255, 255, 255, 0.20) !important;
        border-radius: 14px !important; padding: 1.5rem 1.4rem !important;
    }
    [data-testid="stFileUploaderDropzone"]:hover { border-color: rgba(16, 185, 129, 0.60) !important; background-color: #121B2C !important; }
    [data-testid="stFileUploaderDropzone"] small, [data-testid="stFileUploaderDropzone"] span { color: #CBD5E1 !important; }
    [data-testid="stFileUploaderDropzone"] button {
        background: rgba(16, 185, 129, 0.16) !important; border: 1px solid rgba(16, 185, 129, 0.48) !important;
        color: #A7F3D0 !important; border-radius: 9px !important; font-size: 14px !important; font-weight: 500 !important; padding: 0.42rem 1.05rem !important;
    }

    /* --- KARTLAR & SPLIT-VIEW --- */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #101622;
        border: 1px solid rgba(255, 255, 255, 0.09) !important;
        border-radius: 16px !important;
        padding: 0.85rem 1.15rem !important;
    }

    .st-key-img_preview_box {
        background-color: #0B101A !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        border-radius: 12px !important;
        padding: 12px !important;
    }
    .st-key-img_preview_box [data-testid="stImage"] {
        display: flex !important;
        justify-content: center !important;
        width: 100% !important;
    }
    .st-key-img_preview_box [data-testid="stImage"] img {
        width: 100% !important;
        height: auto !important;
        max-height: none !important;
        object-fit: contain !important;
        border-radius: 6px !important;
    }

    .st-key-split_controls { margin-bottom: 0.55rem !important; }
    .st-key-split_controls [data-testid="stButtonGroup"] button {
        font-size: 12.5px !important;
        min-height: 32px !important;
        height: 32px !important;
        color: #CBD5E1 !important;
        border-color: rgba(255, 255, 255, 0.13) !important;
    }

    .panel-kicker {
        font-size: 12px; font-weight: 600; letter-spacing: 0.07em;
        color: #94A3B8; text-transform: uppercase; line-height: 1.25; margin: 0;
    }
    .session-heading {
        font-size: 18px; font-weight: 600; color: #FFFFFF;
        letter-spacing: -0.015em; margin: 2px 0 0 0; line-height: 1.25;
    }
    .panel-divider { border: 0; border-top: 1px solid rgba(255, 255, 255, 0.08); margin: 0.55rem 0 0.9rem 0; }

    .quality-pill {
        display: inline-flex; align-items: center; gap: 6px;
        font-size: 12.5px; font-weight: 500; padding: 4px 11px;
        border-radius: 999px; white-space: nowrap;
    }
    .q-good { color: #6EE7B7; border: 1px solid rgba(16, 185, 129, 0.36); background: rgba(16, 185, 129, 0.10); }
    .q-warn { color: #FCD34D; border: 1px solid rgba(245, 158, 11, 0.38); background: rgba(245, 158, 11, 0.11); }
    .q-bad  { color: #FCA5A5; border: 1px solid rgba(239, 68, 68, 0.38);  background: rgba(239, 68, 68, 0.11); }

    .st-key-img_toolbar button,
    .st-key-img_toolbar [data-testid="stPopover"] button,
    .st-key-rename_btn [data-testid="stPopover"] button,
    .st-key-zoom_btn button {
        background: rgba(255, 255, 255, 0.04) !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
        color: #E2E8F0 !important;
        border-radius: 9px !important;
        font-size: 12.5px !important;
        font-weight: 500 !important;
        min-height: 36px !important;
        padding: 0.25rem 0.6rem !important;
        white-space: nowrap !important;
    }
    .st-key-img_toolbar button p, .st-key-rename_btn button p, .st-key-zoom_btn button p { color: #E2E8F0 !important; }
    .st-key-img_toolbar button:hover,
    .st-key-img_toolbar [data-testid="stPopover"] button:hover,
    .st-key-rename_btn [data-testid="stPopover"] button:hover,
    .st-key-zoom_btn button:hover {
        background: rgba(16, 185, 129, 0.14) !important; border-color: rgba(16, 185, 129, 0.48) !important; color: #6EE7B7 !important;
    }

    .analysis-h2 { font-size: 20px; font-weight: 600; color: #FFFFFF; letter-spacing: -0.015em; margin: 0 0 4px 0; }
    .analysis-sub { font-size: 13.5px; color: #94A3B8; margin: 0 0 12px 0; }

    /* --- KULLANICI SORUSU vs AI YANITI --- */
    .user-q-card {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.12), rgba(16, 185, 129, 0.05));
        border: 1px solid rgba(16, 185, 129, 0.30);
        border-left: 3.5px solid #10B981;
        border-radius: 12px;
        padding: 12px 15px;
        margin: 14px 0 8px 0;
    }
    .msg-role-row {
        display: flex; align-items: center; justify-content: space-between; margin-bottom: 6px;
    }
    .role-badge-user {
        display: inline-flex; align-items: center; gap: 6px;
        font-size: 11px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: #6EE7B7;
    }
    .role-badge-ai {
        display: inline-flex; align-items: center; gap: 6px;
        font-size: 11px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: #93C5FD;
    }
    .msg-time { font-size: 11.5px; color: #94A3B8; font-weight: 500; }
    .user-q-text { font-size: 15px; font-weight: 500; color: #F8FAFC; line-height: 1.55; white-space: pre-wrap; }

    .ai-header-bar {
        display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px;
        background: rgba(59, 130, 246, 0.08);
        border: 1px solid rgba(59, 130, 246, 0.22);
        border-left: 3.5px solid #3B82F6;
        border-radius: 10px;
        padding: 8px 13px;
        margin: 6px 0 10px 0;
    }
    .ai-header-meta { font-size: 12px; color: #CBD5E1; font-weight: 500; }
    .turn-sep { border: 0; border-top: 1px dashed rgba(255, 255, 255, 0.09); margin: 18px 0 6px 0; }

    .verify-strip-ok {
        background: rgba(16, 185, 129, 0.10); border: 1px solid rgba(16, 185, 129, 0.35);
        color: #A7F3D0; border-radius: 10px; padding: 9px 13px; font-size: 13px; font-weight: 500; margin: 4px 0 12px 0;
    }
    .verify-strip-warn {
        background: rgba(245, 158, 11, 0.11); border: 1px solid rgba(245, 158, 11, 0.40);
        color: #FDE68A; border-radius: 10px; padding: 9px 13px; font-size: 13px; font-weight: 500; margin: 4px 0 12px 0;
    }
    .legacy-file-notice {
        background: rgba(59, 130, 246, 0.08); border: 1px solid rgba(59, 130, 246, 0.25);
        color: #BFDBFE; border-radius: 10px; padding: 9px 14px; font-size: 13px; margin: 0 0 12px 0;
    }

    .attach-row { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
    .attach-chip {
        display: inline-flex; align-items: center; gap: 5px; font-size: 12px; color: #93C5FD;
        background: rgba(59, 130, 246, 0.12); border: 1px solid rgba(59, 130, 246, 0.28);
        border-radius: 8px; padding: 3px 10px; word-break: break-all;
    }
    .attach-chip-audio {
        color: #FCD34D; background: rgba(245, 158, 11, 0.12); border-color: rgba(245, 158, 11, 0.32);
    }

    .studio-table { width: 100%; border-collapse: collapse; margin: 10px 0 16px 0; font-size: 14.5px; }
    .studio-table thead tr { background: rgba(255, 255, 255, 0.045); border-top: 1px solid rgba(255, 255, 255, 0.10); border-bottom: 1px solid rgba(255, 255, 255, 0.11); }
    .studio-table th { text-align: left; padding: 11px 13px; font-size: 13px; font-weight: 600; color: #CBD5E1; }
    .studio-table td { padding: 11px 13px; border-bottom: 1px solid rgba(255, 255, 255, 0.065); color: #F1F5F9; vertical-align: top; }
    .studio-table td.col-key { color: #E2E8F0; font-weight: 500; width: 30%; }
    .studio-table td.col-ocr-ok { color: #34D399; font-weight: 500; white-space: nowrap; width: 22%; }
    .studio-table td.col-ocr-muted { color: #FCD34D; white-space: nowrap; width: 22%; }

    .st-key-ghost_actions button,
    [class*="st-key-export_row"] button {
        background: rgba(255, 255, 255, 0.035) !important; border: 1px solid rgba(255, 255, 255, 0.13) !important;
        color: #E2E8F0 !important; border-radius: 9px !important; font-size: 13.5px !important; font-weight: 500 !important;
        padding: 0.42rem 0.85rem !important; min-height: 38px !important;
    }
    .st-key-ghost_actions button p, [class*="st-key-export_row"] button p { color: #E2E8F0 !important; }
    .st-key-ghost_actions button:hover, [class*="st-key-export_row"] button:hover {
        border-color: rgba(16, 185, 129, 0.50) !important; color: #A7F3D0 !important; background: rgba(16, 185, 129, 0.10) !important;
    }

    .meta-line { font-size: 14px; color: #CBD5E1; margin-bottom: 10px; }
    .meta-line strong { color: #FFFFFF; }
    .summary-box { font-size: 14.5px; line-height: 1.65; color: #E2E8F0; margin-top: 12px; }
    .summary-box strong { color: #FFFFFF; }

    .kpi-card { background: #101622; border: 1px solid rgba(255, 255, 255, 0.09); border-radius: 14px; padding: 18px 20px; }
    .kpi-label { font-size: 11.5px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.07em; color: #A8B3C5; margin-bottom: 6px; }
    .kpi-val { font-size: 28px; font-weight: 700; color: #FFFFFF; }
    .kpi-sub { font-size: 12.5px; color: #6EE7B7; margin-top: 4px; }

    .st-key-history_only_wrap { max-width: 960px; margin: 0 auto; }

    [data-testid="stChatInput"] {
        background: #0D131F !important;
        border: 1px solid rgba(255, 255, 255, 0.16) !important;
        border-radius: 14px !important;
    }

    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: #94A3B8 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- SABİTLER & MODLAR ---
MODES = [
    "Serbest Analiz",
    "Belge & Tablo",
    "Ders Notu",
    "Kod Çözücü",
    "Çoklu Karşılaştırma",
]

LEGACY_MODE_MAP = {
    "Serbest Görsel & Metin Sohbeti": "Serbest Analiz",
    "Ders Notu & Özetleme": "Ders Notu",
    "Kod & Hata Çözücü": "Kod Çözücü",
    "Belge & Tablo Birleştirme": "Belge & Tablo",
    "Çoklu Görsel Karşılaştırma": "Çoklu Karşılaştırma",
}

VISION_MODE_INSTRUCTIONS = {
    "Serbest Analiz": (
        "Yalnızca görselde açıkça görülen bilgilere dayanarak sade, net ve Türkçe yanıt ver. "
        "Görselde olmayan hiçbir bilgiyi uydurma, yoksa açıkça belirt."
    ),
    "Ders Notu": (
        "Görseldeki ders notunu veya slaydı temiz başlıklar halinde özetle, kilit kavramları çıkar "
        "ve sonunda 2 kısa çalışma sorusu yaz. Görselde olmayan bilgi ekleme."
    ),
    "Kod Çözücü": (
        "Görseldeki kod veya hata ekranını analiz et. Yanıtını 'Hata Özeti', 'Kök Neden' ve "
        "'Düzeltilmiş Çözüm' başlıklarıyla ver. Okunmayan satır varsa tahmin etme, belirt."
    ),
    "Çoklu Karşılaştırma": (
        "Yüklenen görselleri karşılıklı incele; ortak noktaları, farkları ve varsa sayısal/metinsel "
        "çelişkileri net maddeler halinde raporla."
    ),
}

TEXT_MODE_INSTRUCTIONS = {
    "Serbest Analiz": (
        "Kullanıcının mesajını açık, doğru, sade ve yardımcı bir şekilde Türkçe yanıtla. "
        "Gerektiğinde madde veya örnek kullan."
    ),
    "Ders Notu": (
        "Sorulan konuyu ders notu formatında temiz başlıklar halinde özetle, kilit kavramları çıkar "
        "ve sonunda 2 kısa çalışma sorusu ekle."
    ),
    "Kod Çözücü": (
        "Kod veya hata sorusunu 'Hata Özeti', 'Kök Neden' ve 'Düzeltilmiş Çözüm' başlıklarıyla "
        "net Türkçe yanıtla."
    ),
    "Belge & Tablo": (
        "Kullanıcının mesajını net ve düzenli Türkçe olarak yanıtla; liste veya tablo uygunsa "
        "yapılandırılmış biçimde sun."
    ),
    "Çoklu Karşılaştırma": (
        "Kullanıcının sorduğu kavramları veya metinleri ortak noktalar ve farklar şeklinde "
        "karşılaştırarak net Türkçe yanıtla."
    ),
}

PROVIDER_LABELS = {
    "gemini": "Gemini",
    "ollama": "Ollama",
    "mock": "Mock",
}

PROVIDER_NOTES = {
    "gemini": "Google Bulut API • Görsel + PDF + Ses",
    "ollama": "Yerel / Çevrimdışı Açık Kaynak",
    "mock": "Kotasız Test Sağlayıcısı",
}

SPLIT_LAYOUTS = {
    "Dengeli": [1.0, 1.0],
    "Geniş Görsel": [1.45, 0.85],
    "Geniş Analiz": [0.75, 1.45],
}

_CHAT_INPUT_PARAMS = inspect.signature(st.chat_input).parameters
SUPPORTS_CHAT_AUDIO = "accept_audio" in _CHAT_INPUT_PARAMS
SUPPORTS_CHAT_AUDIO_SR = "audio_sample_rate" in _CHAT_INPUT_PARAMS
SUPPORTS_AUDIO_INPUT = hasattr(st, "audio_input")
SUPPORTS_AUDIO_INPUT_SR = (
    SUPPORTS_AUDIO_INPUT and "sample_rate" in inspect.signature(st.audio_input).parameters
)

AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".webm"}
AUDIO_MIME_MAP = {
    ".wav": "audio/wav",
    ".mp3": "audio/mp3",
    ".m4a": "audio/mp4",
    ".ogg": "audio/ogg",
    ".webm": "audio/webm",
}


# --- SESSION STATE (ERKEN BAŞLATMA) ---
if "current_session_id" not in st.session_state:
    st.session_state.current_session_id = uuid.uuid4().hex[:8]
if "messages" not in st.session_state:
    st.session_state.messages = []
if "active_images" not in st.session_state:
    st.session_state.active_images = []
if "active_img_idx" not in st.session_state:
    st.session_state.active_img_idx = 0
if "active_tab" not in st.session_state:
    st.session_state.active_tab = "studio"
if "selected_mode" not in st.session_state:
    st.session_state.selected_mode = MODES[0]
if "selected_provider" not in st.session_state:
    st.session_state.selected_provider = DEFAULT_PROVIDER if DEFAULT_PROVIDER in PROVIDER_LABELS else "gemini"
if "split_layout" not in st.session_state:
    st.session_state.split_layout = "Dengeli"
if "use_ocr" not in st.session_state:
    st.session_state.use_ocr = True
if "use_cache" not in st.session_state:
    st.session_state.use_cache = True
if "show_boxes" not in st.session_state:
    st.session_state.show_boxes = True
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None
if "pending_audio" not in st.session_state:
    st.session_state.pending_audio = None
if "is_generating" not in st.session_state:
    st.session_state.is_generating = False
if "pending_request" not in st.session_state:
    st.session_state.pending_request = None
if "batch_df" not in st.session_state:
    st.session_state.batch_df = None
if "batch_json" not in st.session_state:
    st.session_state.batch_json = None
if "_box_cache_key" not in st.session_state:
    st.session_state._box_cache_key = None
if "_box_cache_val" not in st.session_state:
    st.session_state._box_cache_val = None
if "_pdf_truncation_note" not in st.session_state:
    st.session_state._pdf_truncation_note = None
if "last_audio_debug" not in st.session_state:
    st.session_state.last_audio_debug = None


def _normalize_audio_mime(mime: str | None, filename: str = "") -> str:
    ext = os.path.splitext(filename or "")[1].lower()
    if ext in AUDIO_MIME_MAP:
        return AUDIO_MIME_MAP[ext]
    m = (mime or "").lower().strip()
    if m in ("audio/x-wav", "audio/wave", "audio/vnd.wave", ""):
        return "audio/wav"
    if m == "audio/mpeg":
        return "audio/mp3"
    if m == "audio/x-m4a":
        return "audio/mp4"
    return m


def _chat_input_kwargs(key: str) -> dict:
    kwargs = {
        "accept_file": "multiple",
        "file_type": ["png", "jpg", "jpeg", "webp", "pdf", "wav", "mp3", "m4a", "ogg"],
        "key": key,
        "disabled": bool(st.session_state.get("is_generating", False)),
    }
    if SUPPORTS_CHAT_AUDIO:
        kwargs["accept_audio"] = True
        if SUPPORTS_CHAT_AUDIO_SR:
            kwargs["audio_sample_rate"] = None
    return kwargs


# --- TÜRKÇE NORMALİZASYON, FUZZY OCR & KESİN MATEMATİK KONTROLÜ ---
_TR_TRANS = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosucgiosu")


def _normalize_tr(text: str) -> str:
    t = str(text or "").translate(_TR_TRANS).lower()
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return " ".join(t.split())


def _clean_display_title(raw_title: str) -> str:
    clean = " ".join((raw_title or "").strip().split()).strip("\"'`.,:;!()[] ")
    if not clean:
        return "Yeni Sohbet"
    letters = [c for c in clean if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) / len(letters) > 0.75:
        tr_lower_map = str.maketrans({"I": "ı", "İ": "i"})
        lowered = clean.translate(tr_lower_map).lower()
        words = []
        for w in lowered.split():
            if not w:
                continue
            first = "İ" if w[0] == "i" else ("I" if w[0] == "ı" else w[0].upper())
            words.append(first + w[1:])
        clean = " ".join(words)
    return clean[:52]


def _pick_extraction_title(result_dict: dict, fallback: str) -> str:
    generic = {"fatura", "belge", "makbuz", "fis", "fiş", "form", "tablo", "rapor", "kurumsal fatura"}
    baslik = (result_dict.get("baslik") or "").strip()
    belge_turu = (result_dict.get("belge_turu") or "").strip()
    fields = result_dict.get("cikarilan_alanlar") or []

    if baslik and _normalize_tr(baslik) not in generic and len(baslik) >= 4:
        return _clean_display_title(baslik)

    extra = ""
    for f in fields:
        k = _normalize_tr(f.get("anahtar", ""))
        v = str(f.get("deger", "")).strip()
        if v and any(tag in k for tag in ("musteri", "kurum", "sirket", "fatura no", "belge no")):
            extra = v
            break
    if belge_turu and extra:
        return _clean_display_title(f"{belge_turu} • {extra}")
    if belge_turu:
        return _clean_display_title(belge_turu)
    return _clean_display_title(fallback)


def _smart_ocr_check(val: str, ocr_text: str) -> tuple[str, bool]:
    badge, is_ok = check_field_in_ocr(str(val), ocr_text)
    if is_ok or not ocr_text or not str(val).strip():
        return badge, is_ok

    raw_val = str(val).strip()
    digit_ratio = sum(ch.isdigit() for ch in raw_val) / max(len(raw_val.replace(" ", "")), 1)
    if digit_ratio >= 0.6:
        return badge, False

    norm_val = _normalize_tr(raw_val)
    norm_ocr = _normalize_tr(ocr_text)
    if len(norm_val) < 5 or not norm_ocr:
        return badge, False

    if norm_val in norm_ocr:
        return "≈ Yakın Eşleşme", True

    best_ratio = 0.0
    for line in ocr_text.splitlines():
        norm_line = _normalize_tr(line)
        if not norm_line:
            continue
        r = difflib.SequenceMatcher(None, norm_val, norm_line).ratio()
        if r > best_ratio:
            best_ratio = r
        v_words = norm_val.split()
        l_words = norm_line.split()
        if len(l_words) > len(v_words) >= 1:
            win = len(v_words)
            for i in range(len(l_words) - win + 1):
                chunk = " ".join(l_words[i : i + win])
                rc = difflib.SequenceMatcher(None, norm_val, chunk).ratio()
                if rc > best_ratio:
                    best_ratio = rc

    if best_ratio >= 0.82:
        return f"≈ Benzer (%{int(best_ratio * 100)})", True
    return badge, False


def _parse_tr_decimal(text: str) -> Decimal | None:
    if text is None:
        return None
    s = str(text).strip()
    patterns = [
        (r"[-+]?(?<!\d)\d{1,3}(?:\.\d{3})+(?:,\d{1,2})?(?!\d)", "tr_grouped"),
        (r"[-+]?(?<!\d)\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?(?!\d)", "us_grouped"),
        (r"[-+]?(?<!\d)\d+(?:[.,]\d{1,2})?(?!\d)", "plain"),
    ]
    for pat, kind in patterns:
        m = re.search(pat, s)
        if not m:
            continue
        num = m.group(0)
        if kind == "tr_grouped":
            num = num.replace(".", "").replace(",", ".")
        elif kind == "us_grouped":
            num = num.replace(",", "")
        else:
            num = num.replace(",", ".")
        try:
            return Decimal(num)
        except InvalidOperation:
            return None
    return None


def _check_invoice_math(fields: list[dict]) -> tuple[str, str] | None:
    subtotal = None
    vat = None
    total = None
    for f in fields:
        key_n = _normalize_tr(f.get("anahtar", ""))
        if any(skip in key_n for skip in ("oran", "yuzde", "adet", "no", "numara", "kod", "id")):
            continue
        amount = _parse_tr_decimal(f.get("deger", ""))
        if amount is None or amount < 0:
            continue
        if "ara toplam" in key_n or "matrah" in key_n or "kdv haric" in key_n:
            subtotal = amount
        elif "kdv" in key_n:
            vat = amount
        elif "genel toplam" in key_n or "odenecek" in key_n or key_n in ("toplam", "toplam tutar"):
            total = amount

    if subtotal is not None and vat is not None and total is not None:
        calc = subtotal + vat
        diff = abs(calc - total)
        if diff <= Decimal("0.50"):
            return ("ok", f"Matematik Tutarlı: Ara Toplam ({subtotal}) + KDV ({vat}) = {calc} ≈ Toplam ({total})")
        return (
            "warn",
            f"Matematik Kontrolü Uyarısı: Ara Toplam ({subtotal}) + KDV ({vat}) = {calc}, "
            f"ancak belgedeki Toplam {total} (Fark: {diff}).",
        )
    return None


def _smart_verify_with_ocr(images: list[Image.Image], answer_text: str) -> dict:
    ver = verify_with_ocr(images, answer_text)
    if not isinstance(ver, dict) or ver.get("status") != "warning":
        return ver

    ocr_text = ver.get("ocr_text") or ""
    if not ocr_text:
        return ver

    norm_ocr_digits = re.sub(r"[^0-9]+", "", ocr_text)
    unmatched = ver.get("unmatched_numbers")
    if isinstance(unmatched, list) and unmatched:
        still_missing = []
        for item in unmatched:
            raw_item = str(item).strip()
            item_digits = re.sub(r"[^0-9]+", "", raw_item)
            if raw_item in ocr_text or (len(item_digits) >= 4 and item_digits in norm_ocr_digits):
                continue
            still_missing.append(raw_item)
        if not still_missing:
            ver = dict(ver)
            ver["status"] = "verified"
            ver["confidence_label"] = "Yüksek Güven (Çift Kanal Doğrulandı)"
            ver["summary"] = "Model yanıtı ile OCR metni uyumlu (tarih/biçim farkı normalize edildi)."
            ver["unmatched_numbers"] = []
    else:
        m = re.search(r"bulunamadı:\s*(.+)$", str(ver.get("summary", "")))
        if m:
            tokens = [t.strip() for t in m.group(1).split(",") if t.strip()]
            still_missing = []
            for tok in tokens:
                d_tok = re.sub(r"[^0-9]+", "", tok)
                if tok in ocr_text or (len(d_tok) >= 4 and d_tok in norm_ocr_digits):
                    continue
                still_missing.append(tok)
            if tokens and not still_missing:
                ver = dict(ver)
                ver["status"] = "verified"
                ver["confidence_label"] = "Yüksek Güven (Çift Kanal Doğrulandı)"
                ver["summary"] = "Model yanıtı ile OCR metni uyumlu."
    return ver


def _enhanced_mask_sensitive_info(pil_img: Image.Image) -> tuple[Image.Image, int]:
    base_masked, base_count = mask_sensitive_info(pil_img)

    try:
        data = pytesseract.image_to_data(pil_img, lang="tur+eng", output_type=pytesseract.Output.DICT)
    except Exception:
        try:
            data = pytesseract.image_to_data(pil_img, output_type=pytesseract.Output.DICT)
        except Exception:
            return base_masked, base_count

    n = len(data.get("text", []))
    lines: dict[tuple[int, int, int], list[dict]] = {}
    for i in range(n):
        txt = (data["text"][i] or "").strip()
        if not txt:
            continue
        key = (int(data["block_num"][i]), int(data["par_num"][i]), int(data["line_num"][i]))
        lines.setdefault(key, []).append(
            {
                "text": txt,
                "x": int(data["left"][i]),
                "y": int(data["top"][i]),
                "w": int(data["width"][i]),
                "h": int(data["height"][i]),
            }
        )

    extra_boxes = []
    for tokens in lines.values():
        tokens.sort(key=lambda t: t["x"])

        for idx_t, tok in enumerate(tokens):
            if "@" in tok["text"]:
                start_i = idx_t
                while start_i > 0:
                    prev = tokens[start_i - 1]
                    gap = tokens[start_i]["x"] - (prev["x"] + prev["w"])
                    if gap < max(prev["h"], 24) and re.match(r"^[A-Za-z0-9._%+-]+$", prev["text"]):
                        start_i -= 1
                    else:
                        break
                span = tokens[start_i : idx_t + 1]
                extra_boxes.append(
                    (
                        min(t["x"] for t in span),
                        min(t["y"] for t in span),
                        max(t["x"] + t["w"] for t in span),
                        max(t["y"] + t["h"] for t in span),
                    )
                )

        run = []
        for tok in tokens:
            cleaned = re.sub(r"[\s()\-+]", "", tok["text"])
            if cleaned.isdigit() or re.match(r"^TR\d{2,}$", cleaned, flags=re.IGNORECASE):
                if run:
                    prev = run[-1]
                    gap = tok["x"] - (prev["x"] + prev["w"])
                    if gap > max(prev["h"] * 2.2, 45):
                        if len(run) >= 2 and sum(len(re.sub(r"\D", "", r["text"])) for r in run) >= 10:
                            extra_boxes.append(
                                (
                                    min(r["x"] for r in run),
                                    min(r["y"] for r in run),
                                    max(r["x"] + r["w"] for r in run),
                                    max(r["y"] + r["h"] for r in run),
                                )
                            )
                        run = []
                run.append(tok)
            else:
                if len(run) >= 2 and sum(len(re.sub(r"\D", "", r["text"])) for r in run) >= 10:
                    extra_boxes.append(
                        (
                            min(r["x"] for r in run),
                            min(r["y"] for r in run),
                            max(r["x"] + r["w"] for r in run),
                            max(r["y"] + r["h"] for r in run),
                        )
                    )
                run = []
        if len(run) >= 2 and sum(len(re.sub(r"\D", "", r["text"])) for r in run) >= 10:
            extra_boxes.append(
                (
                    min(r["x"] for r in run),
                    min(r["y"] for r in run),
                    max(r["x"] + r["w"] for r in run),
                    max(r["y"] + r["h"] for r in run),
                )
            )

    if not extra_boxes:
        return base_masked, base_count

    arr = np.array(base_masked.convert("RGB"))
    h_img, w_img = arr.shape[:2]
    pad = 6
    added = 0
    for x1, y1, x2, y2 in extra_boxes:
        rx1 = max(0, x1 - pad)
        ry1 = max(0, y1 - pad)
        rx2 = min(w_img, x2 + pad)
        ry2 = min(h_img, y2 + pad)
        if rx2 <= rx1 or ry2 <= ry1:
            continue
        roi = arr[ry1:ry2, rx1:rx2]
        blurred = cv2.GaussianBlur(roi, (35, 35), 0)
        arr[ry1:ry2, rx1:rx2] = (blurred * 0.72 + np.full_like(blurred, 185) * 0.28).astype(np.uint8)
        added += 1

    return Image.fromarray(arr), max(base_count, added) + (1 if (base_count > 0 and added > 1) else 0)


# --- SES İŞLEME ---
def _prepare_wav_audio(audio_bytes: bytes) -> tuple[bytes, dict]:
    if not audio_bytes or len(audio_bytes) < 64:
        return audio_bytes, {
            "ok": False,
            "reason": "Boş ses verisi alındı. '🎤 Ses' butonundan kaydedip önce oynatıcıda dinleyerek gönderebilirsiniz.",
            "stats": "0 byte",
        }
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
    except Exception:
        return audio_bytes, {
            "ok": True,
            "duration": None,
            "rms": None,
            "normalized": False,
            "stats": f"{max(1, round(len(audio_bytes) / 1024))} KB (sıkıştırılmış ses)",
        }

    duration = n_frames / float(framerate or 1)
    if duration < 0.30:
        return audio_bytes, {
            "ok": False,
            "reason": "Ses kaydı çok kısa (0.3 sn altı). Mikrofona basıp cümlenizi bitirdikten sonra durdurun.",
            "duration": round(duration, 2),
            "stats": f"{framerate} Hz • {n_channels} kanal • {duration:.2f} sn",
        }

    if sampwidth == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 4:
        arr_i32 = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        arr_f32 = np.frombuffer(raw, dtype=np.float32)
        arr = arr_f32 if (arr_f32.size and np.isfinite(arr_f32).all() and np.max(np.abs(arr_f32)) <= 2.0) else arr_i32
    else:
        return audio_bytes, {
            "ok": True,
            "duration": round(duration, 1),
            "rms": None,
            "normalized": False,
            "stats": f"{framerate} Hz • {n_channels} kanal • {sampwidth * 8}-bit • {duration:.1f} sn",
        }

    if n_channels > 1:
        arr = arr.reshape(-1, n_channels).mean(axis=1)

    rms = float(np.sqrt(np.mean(arr ** 2))) if arr.size else 0.0
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    stats_str = f"{framerate} Hz • {n_channels} kanal • {sampwidth * 8}-bit • {duration:.1f} sn • tepe={peak:.4f}"

    if peak < 0.0003:
        return audio_bytes, {
            "ok": False,
            "reason": (
                "Kayıt tamamen sıfır (dijital sessizlik) olarak geldi. "
                "Yan taraftaki '🎤 Ses' butonunu (ön dinlemeli kayıt) veya '＋' ile ses dosyası yüklemeyi deneyebilirsiniz."
            ),
            "duration": round(duration, 1),
            "rms": rms,
            "stats": stats_str,
        }

    normalized = False
    out_bytes = audio_bytes
    if 0 < peak < 0.50:
        gain = min(0.85 / peak, 25.0)
        boosted = np.clip(arr * gain, -1.0, 1.0)
        int16_out = (boosted * 32767.0).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf_out:
            wf_out.setnchannels(1)
            wf_out.setsampwidth(2)
            wf_out.setframerate(framerate)
            wf_out.writeframes(int16_out.tobytes())
        out_bytes = buf.getvalue()
        normalized = True
        stats_str += f" • kazanç x{gain:.1f}"

    return out_bytes, {
        "ok": True,
        "duration": round(duration, 1),
        "rms": rms,
        "normalized": normalized,
        "stats": stats_str,
    }


def _generate_with_audio_gemini(
    audio_bytes: bytes,
    mime_type: str,
    prompt_text: str,
    images: list[Image.Image],
) -> str:
    from google import genai
    from google.genai import types

    if len(audio_bytes) > 19 * 1024 * 1024:
        raise ValueError("Ses kaydı 19 MB sınırını aşıyor. Daha kısa bir kayıt deneyin.")

    provider = get_provider("gemini")
    client = getattr(provider, "client", None)
    if client is None:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("Sesli girdi için .env içinde GEMINI_API_KEY tanımlı olmalıdır.")
        client = genai.Client(api_key=api_key)

    model_name = (
        getattr(provider, "model", None)
        or getattr(provider, "_model", None)
        or getattr(provider, "model_name", None)
        or getattr(config_module, "GEMINI_MODEL", None)
        or getattr(config_module, "MODEL_NAME", None)
        or os.getenv("GEMINI_MODEL")
        or "gemini-2.5-flash"
    )
    if not isinstance(model_name, str) or not model_name.strip():
        model_name = "gemini-2.5-flash"

    contents = [
        prompt_text,
        types.Part.from_bytes(data=audio_bytes, mime_type=_normalize_audio_mime(mime_type)),
    ]
    for img in images:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="PNG")
        contents.append(types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png"))

    resp = client.models.generate_content(model=model_name, contents=contents)
    return getattr(resp, "text", None) or ""


def _extract_transcript_and_title(raw_answer: str) -> tuple[str | None, str | None, str]:
    title = None
    transcript = None
    remaining_lines = []
    for i, line in enumerate(raw_answer.splitlines()):
        stripped = line.strip()
        if i <= 3 and title is None:
            mt = re.match(
                r"^\*{0,2}\[?\s*BA[ŞS]LIK\s*:\s*([^\]\n*]+)\]?\*{0,2}\s*$",
                stripped,
                flags=re.IGNORECASE,
            )
            if mt:
                title = mt.group(1).strip().strip("\"'`.,:;!")
                continue
        if i <= 3 and transcript is None:
            mtr = re.match(
                r"^\*{0,2}\[?\s*TRANSKR[İI]PT\s*:\s*([^\]\n*]+)\]?\*{0,2}\s*$",
                stripped,
                flags=re.IGNORECASE,
            )
            if mtr:
                transcript = mtr.group(1).strip().strip("\"'`")
                continue
        remaining_lines.append(line)

    body = "\n".join(remaining_lines).strip()
    return title, transcript, (body if body else raw_answer)


# --- JSON PARSER ---
def _parse_json_object(raw_text: str) -> dict | None:
    if not raw_text:
        return None
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.IGNORECASE | re.MULTILINE)
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _extract_document_any_provider(pil_img: Image.Image, instruction: str, provider_name: str, doc_name: str) -> dict:
    if provider_name == "mock":
        return {
            "belge_turu": "Mock Test Belgesi",
            "baslik": doc_name,
            "ozet": "Kotasız test sağlayıcısı ile örnek çıkarım oluşturuldu.",
            "cikarilan_alanlar": [
                {"anahtar": "Mod", "deger": "Mock (Kotasız Test)"},
                {"anahtar": "Durum", "deger": "Örnek satır oluşturuldu"},
            ],
            "okunamayan_veya_eksik_bilgiler": [],
        }

    if provider_name == "gemini":
        return extract_structured_data(pil_img, instruction).model_dump()

    provider = get_provider(provider_name)
    json_prompt = (
        f"{instruction}\n\n"
        "Yanıtını SADECE geçerli bir JSON nesnesi olarak döndür. Şema:\n"
        '{"belge_turu": "Belge türü", "baslik": "Kısa başlık", "ozet": "Kısa özet", '
        '"cikarilan_alanlar": [{"anahtar": "Alan adı", "deger": "Alan değeri"}], '
        '"okunamayan_veya_eksik_bilgiler": []}'
    )
    raw = provider.generate(json_prompt, [pil_img])
    parsed = _parse_json_object(raw)
    if parsed is not None:
        return {
            "belge_turu": parsed.get("belge_turu", "Belge"),
            "baslik": parsed.get("baslik") or doc_name,
            "ozet": parsed.get("ozet", ""),
            "cikarilan_alanlar": parsed.get("cikarilan_alanlar") or [],
            "okunamayan_veya_eksik_bilgiler": parsed.get("okunamayan_veya_eksik_bilgiler") or [],
        }

    return {
        "belge_turu": f"{PROVIDER_LABELS.get(provider_name, provider_name)} Çıktısı",
        "baslik": doc_name,
        "ozet": raw.strip()[:500],
        "cikarilan_alanlar": [{"anahtar": "Ham Özet", "deger": raw.strip()[:220]}],
        "okunamayan_veya_eksik_bilgiler": [],
    }


def _count_pdf_pages(pdf_bytes: bytes) -> int | None:
    try:
        import pypdfium2 as pdfium

        doc = pdfium.PdfDocument(pdf_bytes)
        try:
            return len(doc)
        finally:
            doc.close()
    except Exception:
        return None


# --- KALICI DOSYA SAKLAMA ---
def _session_upload_dir(session_id: str) -> str:
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", str(session_id)) or "default"
    return os.path.join(UPLOADS_ROOT, safe_id)


def _read_manifest(session_id: str) -> list[dict]:
    path = os.path.join(_session_upload_dir(session_id), "manifest.json")
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception:
        return []


def _write_manifest(session_id: str, manifest: list[dict]):
    sdir = _session_upload_dir(session_id)
    os.makedirs(sdir, exist_ok=True)
    with open(os.path.join(sdir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


def _persist_and_append_image(label: str, pil_img: Image.Image):
    session_id = st.session_state.current_session_id
    sdir = _session_upload_dir(session_id)
    os.makedirs(sdir, exist_ok=True)

    manifest = _read_manifest(session_id)
    file_id = uuid.uuid4().hex[:8]
    work_fname = f"{file_id}_work.png"
    orig_fname = f"{file_id}_orig.png"

    rgb_img = pil_img.convert("RGB")
    rgb_img.save(os.path.join(sdir, work_fname), format="PNG")
    rgb_img.save(os.path.join(sdir, orig_fname), format="PNG")

    manifest.append({"name": label, "work": work_fname, "orig": orig_fname})
    _write_manifest(session_id, manifest)

    st.session_state.active_images.append(
        {
            "name": label,
            "image": rgb_img,
            "original": rgb_img.copy(),
            "work_file": work_fname,
            "orig_file": orig_fname,
        }
    )
    st.session_state.active_img_idx = len(st.session_state.active_images) - 1
    st.session_state._box_cache_key = None


def _update_persisted_working_image(idx: int, new_img: Image.Image):
    item = st.session_state.active_images[idx]
    work_file = item.get("work_file")
    if not work_file:
        return
    sdir = _session_upload_dir(st.session_state.current_session_id)
    os.makedirs(sdir, exist_ok=True)
    try:
        new_img.convert("RGB").save(os.path.join(sdir, work_file), format="PNG")
    except Exception:
        pass


def _load_session_images(session_id: str) -> list[dict]:
    sdir = _session_upload_dir(session_id)
    manifest = _read_manifest(session_id)
    loaded = []
    for entry in manifest:
        work_fname = entry.get("work")
        orig_fname = entry.get("orig") or work_fname
        if not work_fname:
            continue
        work_path = os.path.join(sdir, work_fname)
        orig_path = os.path.join(sdir, orig_fname)
        if not os.path.exists(work_path):
            continue
        try:
            with Image.open(work_path) as im:
                work_img = im.convert("RGB").copy()
            if os.path.exists(orig_path):
                with Image.open(orig_path) as im_o:
                    orig_img = im_o.convert("RGB").copy()
            else:
                orig_img = work_img.copy()
            loaded.append(
                {
                    "name": entry.get("name", work_fname),
                    "image": work_img,
                    "original": orig_img,
                    "work_file": work_fname,
                    "orig_file": orig_fname,
                }
            )
        except Exception:
            continue
    return loaded


def _delete_session_uploads(session_id: str):
    sdir = _session_upload_dir(session_id)
    if os.path.isdir(sdir):
        shutil.rmtree(sdir, ignore_errors=True)


# --- EK GRUPLAMA, RAPOR & OTURUM YARDIMCILARI ---
def _format_attachment_labels(attachments) -> list[str]:
    if not attachments:
        return []
    if isinstance(attachments, str):
        raw = attachments.strip()
        if raw.startswith("["):
            try:
                parsed = json.loads(raw)
                attachments = parsed if isinstance(parsed, list) else [raw]
            except Exception:
                attachments = [raw]
        else:
            attachments = [p.strip() for p in raw.split(",") if p.strip()]

    grouped: dict[str, list[str]] = {}
    order: list[str] = []
    for name in attachments:
        name_str = str(name).strip()
        m = re.match(r"^(.*?)\s*\((Sayfa\s*\d+)\)\s*$", name_str, flags=re.IGNORECASE)
        if m:
            base, page = m.group(1).strip(), m.group(2).strip()
            if base not in grouped:
                grouped[base] = []
                order.append(base)
            grouped[base].append(page)
        else:
            if name_str not in grouped:
                grouped[name_str] = []
                order.append(name_str)

    chips = []
    for base in order:
        pages = grouped[base]
        if len(pages) > 1:
            chips.append(f"{base} • {len(pages)} sayfa")
        elif len(pages) == 1:
            chips.append(f"{base} • {pages[0]}")
        else:
            chips.append(base)
    return chips


def _build_default_upload_prompt(attached_names: list[str], mode: str) -> str:
    if mode == "Belge & Tablo":
        return "Belgedeki tüm önemli bilgileri çıkar."
    if any(".pdf" in n.lower() for n in attached_names):
        return "Yüklenen PDF belgesini analiz edip özetler misin?"
    if len(attached_names) > 1:
        return "Yüklenen görselleri analiz edip özetler misin?"
    return "Bu görseli analiz edip özetler misin?"


def build_enhanced_markdown_report(
    session_id: str,
    messages: list[dict],
    mode: str,
    provider: str,
    use_ocr: bool,
) -> str:
    channel_label = "Çift Kanallı (AI + Tesseract OCR)" if use_ocr else "Tek Kanal (Doğrudan Model)"
    lines = [
        f"# ÇokModlu AI — Analiz Raporu (#{session_id})",
        "",
        f"- **Oluşturulma Tarihi:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"- **Çalışma Modu:** {mode}",
        f"- **Model Sağlayıcı:** {PROVIDER_LABELS.get(provider, provider.upper())}",
        f"- **Doğrulama Kanalı:** {channel_label}",
        "",
    ]

    for msg in messages:
        role = "Kullanıcı" if msg["role"] == "user" else "ÇokModlu AI"
        lines.append(f"## {role} ({msg.get('timestamp', '')})")
        chips = _format_attachment_labels(msg.get("attachments"))
        if chips:
            lines.append(f"- **Ekler:** {', '.join(chips)}")
            lines.append("")
        if msg.get("extraction"):
            data = msg["extraction"]
            lines.append(f"- **Belge Türü:** {data.get('belge_turu', '-')}")
            lines.append(f"- **Başlık:** {data.get('baslik') or '-'}")
            lines.append(f"- **Özet:** {data.get('ozet', '')}")
            fields = data.get("cikarilan_alanlar") or []
            if fields:
                lines.append("")
                lines.append("| Alan | Değer |")
                lines.append("| :--- | :--- |")
                for f in fields:
                    lines.append(f"| {f['anahtar']} | {f['deger']} |")
            missing = data.get("okunamayan_veya_eksik_bilgiler") or []
            if missing:
                lines.append(f"\n- **Eksik / Okunamayan Alanlar:** {', '.join(missing)}")
        else:
            lines.append(msg.get("content", ""))

        ver = msg.get("verification")
        if ver:
            lines.append(f"\n> **Doğrulama:** {ver.get('confidence_label', '')} — {ver.get('summary', '')}")
        lines.append("")
    return "\n".join(lines)


def update_session_title(session_id: str, new_title: str):
    clean = _clean_display_title(new_title)
    if not clean:
        return
    try:
        with sqlite3.connect(db_module.DB_PATH) as conn:
            conn.execute("UPDATE sessions SET title = ? WHERE id = ?", (clean, session_id))
            conn.commit()
    except Exception:
        pass


def clear_all_sessions():
    try:
        with sqlite3.connect(db_module.DB_PATH) as conn:
            conn.execute("DELETE FROM messages")
            conn.execute("DELETE FROM sessions")
            conn.commit()
    except Exception:
        pass
    if os.path.isdir(UPLOADS_ROOT):
        shutil.rmtree(UPLOADS_ROOT, ignore_errors=True)
    os.makedirs(UPLOADS_ROOT, exist_ok=True)


def _extract_smart_title(raw_answer: str) -> tuple[str | None, str]:
    title, _, body = _extract_transcript_and_title(raw_answer)
    return title, body


def _build_fallback_title(user_text: str) -> str:
    cleaned = " ".join((user_text or "").strip().split())
    noise_patterns = [
        r"\b(belgedeki|görseldeki|gorseldeki|dosyadaki|fotoğraftaki|resimdeki|yüklenen|yuklenen)\b",
        r"\b(tüm|bütün|olan|lütfen|bana|şu|bu|bir|için|göre|olarak)\b",
        r"\b(yapılandırılmış|tablo|şeklinde|çıkar|cikar|özetle|ozetle|özetler misin|analiz et|anlat|nedir|nasıl|nasil|yaz|söyle|var mı|varmı)\b",
    ]
    short = cleaned
    for pat in noise_patterns:
        short = re.sub(pat, " ", short, flags=re.IGNORECASE)
    short = " ".join(short.split()).strip(".,:;!?- ")
    if len(short.split()) < 2:
        short = cleaned
    words = short.split()
    title = " ".join(words[:6])
    if len(title) > 48:
        title = title[:48].rsplit(" ", 1)[0]
    return _clean_display_title(title or "Yeni Sohbet")


def prepare_uploaded_image(uploaded_file):
    suffix = os.path.splitext(uploaded_file.name)[1] or ".png"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        tmp_path = tmp.name
    try:
        img = validate_and_prepare_image(tmp_path)
        img_copy = img.copy()
        img.close()
        return img_copy
    except (UnidentifiedImageError, OSError):
        raise ValueError("Geçerli bir görsel dosyası değil veya dosya bozuk.")
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def add_uploaded_file_to_session(uploaded_file) -> list[str]:
    added = []
    if uploaded_file.name.lower().endswith(".pdf"):
        raw_bytes = uploaded_file.getvalue()
        total_pages = _count_pdf_pages(raw_bytes)
        pages = pdf_bytes_to_images(raw_bytes, max_pages=MAX_PDF_PAGES)
        if total_pages is not None and total_pages > MAX_PDF_PAGES:
            st.toast(
                f"'{uploaded_file.name}' ({total_pages} sayfa): hız ve kota için ilk {MAX_PDF_PAGES} sayfa yüklendi."
            )
            st.session_state._pdf_truncation_note = (
                f"'{uploaded_file.name}' toplam {total_pages} sayfa; ilk {MAX_PDF_PAGES} sayfa alındı."
            )
        for page_label, pil_img in pages:
            label = f"{uploaded_file.name} ({page_label})"
            _persist_and_append_image(label, pil_img)
            added.append(label)
    else:
        img = prepare_uploaded_image(uploaded_file)
        _persist_and_append_image(uploaded_file.name, img)
        added.append(uploaded_file.name)
    return added


def start_new_chat():
    st.session_state.current_session_id = uuid.uuid4().hex[:8]
    st.session_state.messages = []
    st.session_state.active_images = []
    st.session_state.active_img_idx = 0
    st.session_state.pending_prompt = None
    st.session_state.pending_audio = None
    st.session_state.pending_request = None
    st.session_state.is_generating = False
    st.session_state._box_cache_key = None
    st.session_state._pdf_truncation_note = None
    st.session_state.batch_df = None
    st.session_state.batch_json = None
    st.session_state.last_audio_debug = None


def _queue_request(
    user_text: str,
    attached_names: list[str],
    audio_bytes: bytes | None = None,
    audio_mime: str = "audio/wav",
):
    """İsteği kuyruğa alır, gönder butonunu kilitlemek için is_generating=True ile rerun atar."""
    if st.session_state.is_generating:
        return
    st.session_state.pending_request = {
        "user_text": user_text,
        "attached_names": attached_names,
        "audio_bytes": audio_bytes,
        "audio_mime": audio_mime,
    }
    st.session_state.is_generating = True
    st.rerun()


def _render_live_user_card(text: str, attachment_labels: list[str], now_str: str, status_note: str = "gönderiliyor..."):
    chips_html = ""
    if attachment_labels:
        chip_elems = []
        for c in _format_attachment_labels(attachment_labels):
            if c.lower().startswith("ses kayd"):
                chip_elems.append(f'<span class="attach-chip attach-chip-audio">🎤 {html.escape(c)}</span>')
            else:
                chip_elems.append(f'<span class="attach-chip">▤ {html.escape(c)}</span>')
        chips_html = f'<div class="attach-row">{"".join(chip_elems)}</div>'
    return (
        f'<div class="user-q-card">'
        f'<div class="msg-role-row"><span class="role-badge-user">● SEN</span>'
        f'<span class="msg-time">{html.escape(now_str)} • {html.escape(status_note)}</span></div>'
        f'<div class="user-q-text">{html.escape(text)}</div>'
        f'{chips_html}'
        f'</div>'
    )


# --- TAM EKRAN BELGE BÜYÜTME DİALOGU ---
@st.dialog("Belge Tam Ekran Önizleme", width="large")
def open_fullscreen_viewer(display_img: Image.Image, raw_img: Image.Image, title: str):
    c_info, c_mode = st.columns([2.2, 1.0], vertical_alignment="center")
    with c_info:
        st.caption(f"📄 {title}  •  {raw_img.size[0]}×{raw_img.size[1]} px")
    with c_mode:
        view_opt = st.radio(
            "Görünüm",
            options=["OCR Çerçeveli", "Ham Görsel"],
            horizontal=True,
            label_visibility="collapsed",
            key="modal_view_opt",
        )
    shown = display_img if view_opt == "OCR Çerçeveli" else raw_img
    st.image(shown, width="stretch")


def render_voice_recorder_popover(key_prefix: str):
    disabled = bool(st.session_state.get("is_generating", False))
    with st.popover("🎤 Ses", width="stretch", disabled=disabled):
        if SUPPORTS_AUDIO_INPUT:
            ai_kwargs = {"key": f"{key_prefix}_audio_widget"}
            if SUPPORTS_AUDIO_INPUT_SR:
                ai_kwargs["sample_rate"] = None
            recorded = st.audio_input("Mikrofona basıp konuşun", **ai_kwargs)
            if recorded is not None:
                if st.button(
                    "Sesi Gönder",
                    key=f"{key_prefix}_send_audio",
                    type="primary",
                    width="stretch",
                    disabled=disabled,
                ):
                    st.session_state.pending_audio = (
                        recorded.getvalue(),
                        _normalize_audio_mime(getattr(recorded, "type", None), "kayit.wav"),
                    )
                    st.rerun()
        else:
            st.caption("Bu Streamlit sürümünde yerleşik ses kaydedici yok; aşağıdan ses dosyası yükleyebilirsiniz.")
        st.divider()
        up_aud = st.file_uploader(
            "veya ses dosyası yükle",
            type=["wav", "mp3", "m4a", "ogg"],
            key=f"{key_prefix}_audio_file",
            disabled=disabled,
        )
        if up_aud is not None and st.button(
            "Ses Dosyasını Gönder",
            key=f"{key_prefix}_send_file",
            width="stretch",
            disabled=disabled,
        ):
            st.session_state.pending_audio = (
                up_aud.getvalue(),
                _normalize_audio_mime(getattr(up_aud, "type", None), up_aud.name),
            )
            st.rerun()


def render_session_rename_popover(current_title: str, input_key: str):
    with st.container(key="rename_btn"):
        with st.popover("✎ Adlandır", width="content"):
            new_name = st.text_input("Oturum başlığı", value=current_title, key=input_key)
            if st.button("Kaydet", key=f"{input_key}_save", width="stretch"):
                if new_name.strip():
                    update_session_title(st.session_state.current_session_id, new_name.strip())
                    st.toast("Oturum başlığı güncellendi.")
                    st.rerun()


def render_ai_header_and_verification(
    verification: dict | None,
    provider: str,
    timestamp: str,
    from_cache: bool,
    has_attachment: bool = True,
):
    prov = PROVIDER_LABELS.get((provider or "gemini").lower(), (provider or "GEMINI").upper())
    cache_tag = " • Önbellekten (0 Kota)" if from_cache else ""
    channel_tag = "Çift Kanal OCR" if verification else ("Tek Kanal" if has_attachment else "Metin Yanıtı")

    st.markdown(
        f'<div class="ai-header-bar">'
        f'<span class="role-badge-ai">✦ ÇOKMODLU AI</span>'
        f'<span class="ai-header-meta">{html.escape(prov)} • {channel_tag}{cache_tag} • {html.escape(timestamp)}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if verification:
        status = verification.get("status", "verified")
        label = html.escape(verification.get("confidence_label", "Doğrulandı"))
        summary = html.escape(verification.get("summary", ""))
        cls = "verify-strip-warn" if status == "warning" else "verify-strip-ok"
        icon = "!" if status == "warning" else "✓"
        st.markdown(
            f'<div class="{cls}">{icon} {label} • {summary}</div>',
            unsafe_allow_html=True,
        )


def render_extraction_table(fields: list[dict], ocr_text: str):
    rows_html = []
    for f in fields:
        k = html.escape(str(f.get("anahtar", "")))
        v = html.escape(str(f.get("deger", "")))
        ocr_badge, is_ok = _smart_ocr_check(str(f.get("deger", "")), ocr_text)
        cls = "col-ocr-ok" if is_ok else "col-ocr-muted"
        rows_html.append(
            f"<tr><td class='col-key'>{k}</td><td>{v}</td><td class='{cls}'>{html.escape(ocr_badge)}</td></tr>"
        )
    table_html = (
        "<table class='studio-table'>"
        "<thead><tr><th>Alan</th><th>Değer</th><th>OCR</th></tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def render_messages_feed():
    last_user_had_attachment = False
    for idx, msg in enumerate(st.session_state.messages):
        if msg["role"] == "user":
            if idx > 0:
                st.markdown('<hr class="turn-sep"/>', unsafe_allow_html=True)
            chips = _format_attachment_labels(msg.get("attachments"))
            last_user_had_attachment = len(chips) > 0
            chips_html = ""
            if chips:
                chip_elems = []
                for c in chips:
                    if c.lower().startswith("ses kayd"):
                        chip_elems.append(f'<span class="attach-chip attach-chip-audio">🎤 {html.escape(c)}</span>')
                    else:
                        chip_elems.append(f'<span class="attach-chip">▤ {html.escape(c)}</span>')
                chips_html = f'<div class="attach-row">{"".join(chip_elems)}</div>'
            ts = html.escape(str(msg.get("timestamp", "")))
            st.markdown(
                f'<div class="user-q-card">'
                f'<div class="msg-role-row"><span class="role-badge-user">● SEN</span><span class="msg-time">{ts}</span></div>'
                f'<div class="user-q-text">{html.escape(msg["content"])}</div>'
                f'{chips_html}'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            verification = msg.get("verification")
            ocr_text = (verification or {}).get("ocr_text", "")

            render_ai_header_and_verification(
                verification,
                msg.get("provider", "gemini"),
                msg.get("timestamp", ""),
                msg.get("from_cache", False),
                has_attachment=last_user_had_attachment,
            )

            if msg.get("extraction"):
                data = msg["extraction"]
                b_tur = html.escape(str(data.get("belge_turu", "-")))
                b_baslik = html.escape(str(data.get("baslik") or "Belirtilmemiş"))
                st.markdown(
                    f'<div class="meta-line"><strong>Belge Türü:</strong> {b_tur} &nbsp;|&nbsp; <strong>Başlık:</strong> {b_baslik}</div>',
                    unsafe_allow_html=True,
                )

                fields = data.get("cikarilan_alanlar") or []
                csv_bytes = None
                excel_bytes = None
                df_export = None
                if fields:
                    math_check = _check_invoice_math(fields)
                    if math_check:
                        m_level, m_text = math_check
                        if m_level == "ok":
                            st.success(m_text)
                        else:
                            st.warning(m_text)

                    render_extraction_table(fields, ocr_text)
                    df_export = pd.DataFrame(
                        [
                            {
                                "Alan": str(f["anahtar"]),
                                "Değer": str(f["deger"]),
                                "OCR": _smart_ocr_check(str(f["deger"]), ocr_text)[0],
                            }
                            for f in fields
                        ]
                    )
                    csv_bytes = df_export.to_csv(index=False).encode("utf-8-sig")
                    excel_bytes = dataframe_to_excel_bytes(df_export, "Cikarim")

                json_str = json.dumps(data, ensure_ascii=False, indent=2)
                with st.container(key=f"export_row_{idx}"):
                    d1, d2, d3, _ = st.columns([1, 1, 1, 2.0], gap="small")
                    d1.download_button(
                        "{ } JSON",
                        data=json_str,
                        file_name="cikarim.json",
                        mime="application/json",
                        key=f"dl_json_{idx}",
                        width="stretch",
                    )
                    if csv_bytes is not None:
                        d2.download_button(
                            "▤ CSV",
                            data=csv_bytes,
                            file_name="cikarim.csv",
                            mime="text/csv",
                            key=f"dl_csv_{idx}",
                            width="stretch",
                        )
                    if excel_bytes is not None:
                        d3.download_button(
                            "⊞ Excel",
                            data=excel_bytes,
                            file_name="cikarim.xlsx",
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            key=f"dl_xlsx_{idx}",
                            width="stretch",
                        )

                if df_export is not None:
                    with st.expander("✎ Tabloyu Düzenle & Düzeltilmiş İndir (HITL)", expanded=False):
                        edited_df = st.data_editor(
                            df_export,
                            width="stretch",
                            hide_index=True,
                            num_rows="dynamic",
                            key=f"hitl_editor_{idx}",
                        )
                        e1, e2, e3 = st.columns(3, gap="small")
                        e1.download_button(
                            "Düzeltilmiş JSON",
                            data=json.dumps(edited_df.to_dict(orient="records"), ensure_ascii=False, indent=2),
                            file_name="cikarim_duzeltilmis.json",
                            mime="application/json",
                            key=f"hitl_json_{idx}",
                            width="stretch",
                        )
                        e2.download_button(
                            "Düzeltilmiş CSV",
                            data=edited_df.to_csv(index=False).encode("utf-8-sig"),
                            file_name="cikarim_duzeltilmis.csv",
                            mime="text/csv",
                            key=f"hitl_csv_{idx}",
                            width="stretch",
                        )
                        e3.download_button(
                            "Düzeltilmiş Excel",
                            data=dataframe_to_excel_bytes(edited_df, "Duzeltilmis"),
                            file_name="cikarim_duzeltilmis.xlsx",
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            key=f"hitl_xlsx_{idx}",
                            width="stretch",
                        )

                ozet = html.escape(str(data.get("ozet", "")))
                if ozet:
                    st.markdown(
                        f'<div class="summary-box"><strong>Özet:</strong> {ozet}</div>',
                        unsafe_allow_html=True,
                    )

                missing = data.get("okunamayan_veya_eksik_bilgiler") or []
                if missing:
                    st.warning("Eksik / Okunamayan Alanlar: " + ", ".join(missing))
            else:
                st.markdown(msg["content"])

            if ocr_text:
                with st.expander("Klasik OCR (Tesseract) Ham Kanıtı", expanded=False):
                    st.code(ocr_text, language="text")

    if st.session_state.last_audio_debug:
        dbg = st.session_state.last_audio_debug
        with st.expander("🎤 Son Mikrofon Kaydını Dinle / Teşhis", expanded=dbg.get("warn", False)):
            if dbg.get("message"):
                st.warning(dbg["message"])
            if dbg.get("stats"):
                st.caption(f"Ses teşhisi: {dbg['stats']}")
            st.audio(dbg["bytes"], format=dbg.get("mime", "audio/wav"))

    if (
        st.session_state.selected_mode == "Çoklu Karşılaştırma"
        and len(st.session_state.active_images) >= 2
    ):
        with st.expander("Satır Satır OCR Fark Karşılaştırması", expanded=False):
            ocr_a = run_ocr([st.session_state.active_images[0]["image"]]).get("text", "")
            ocr_b = run_ocr([st.session_state.active_images[1]["image"]]).get("text", "")
            diff_rows = compare_ocr_texts(ocr_a, ocr_b)
            if diff_rows:
                st.dataframe(pd.DataFrame(diff_rows), width="stretch", hide_index=True)
            else:
                st.caption("Karşılaştırılacak metin bulunamadı.")

    if st.session_state.messages:
        st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
        md_report = build_enhanced_markdown_report(
            session_id=st.session_state.current_session_id,
            messages=st.session_state.messages,
            mode=st.session_state.selected_mode,
            provider=st.session_state.selected_provider,
            use_ocr=st.session_state.use_ocr,
        )
        st.download_button(
            "↓ Oturum Raporunu İndir (.md)",
            data=md_report,
            file_name=f"rapor_{st.session_state.current_session_id}.md",
            mime="text/markdown",
            key="dl_session_md",
            width="content",
        )


def handle_chat_submission(submission):
    """Metin, dosya(lar) ve ses kaydını toplayıp kuyruğa alır (buton kilidi ile)."""
    attached_names = []
    uploaded_audio_bytes = None
    uploaded_audio_mime = "audio/wav"

    if getattr(submission, "files", None):
        for f in submission.files:
            ext = os.path.splitext(f.name or "")[1].lower()
            if ext in AUDIO_EXTENSIONS:
                uploaded_audio_bytes = f.getvalue()
                uploaded_audio_mime = _normalize_audio_mime(getattr(f, "type", None), f.name)
                continue
            try:
                attached_names.extend(add_uploaded_file_to_session(f))
            except Exception as e:
                st.error(f"'{f.name}' yüklenemedi: {e}")

    audio_file = getattr(submission, "audio", None)
    user_text = (getattr(submission, "text", None) or "").strip()

    if audio_file is not None:
        audio_bytes = audio_file.getvalue()
        audio_mime = _normalize_audio_mime(getattr(audio_file, "type", None), getattr(audio_file, "name", "kayit.wav"))
        _queue_request(user_text, attached_names, audio_bytes, audio_mime)
        return

    if uploaded_audio_bytes is not None:
        _queue_request(user_text, attached_names, uploaded_audio_bytes, uploaded_audio_mime)
        return

    if not user_text and attached_names:
        user_text = _build_default_upload_prompt(attached_names, st.session_state.selected_mode)
    if user_text:
        _queue_request(user_text, attached_names)
    elif attached_names:
        st.rerun()


def process_user_request(
    user_text: str,
    newly_attached_names: list[str],
    audio_bytes: bytes | None = None,
    audio_mime: str = "audio/wav",
):
    session_id = st.session_state.current_session_id
    selected_mode = st.session_state.selected_mode
    selected_provider = st.session_state.selected_provider
    use_ocr = st.session_state.use_ocr
    use_cache = st.session_state.use_cache

    images_to_send = [item["image"] for item in st.session_state.active_images]
    has_imgs = len(images_to_send) > 0
    has_audio = audio_bytes is not None
    is_first_turn = len(st.session_state.messages) == 0

    attachment_labels = (
        list(newly_attached_names)
        if newly_attached_names
        else ([item["name"] for item in st.session_state.active_images] if has_imgs else [])
    )
    if has_audio:
        size_kb = max(1, round(len(audio_bytes) / 1024))
        attachment_labels.append(f"Ses Kaydı ({size_kb} KB)")

    history_context = build_history_context(st.session_state.messages)
    now_str = datetime.now().strftime("%H:%M")

    # Promptu hemen ekranda sabit tut (cevap gelene kadar kaybolmaz)
    preview_text = user_text or ("Sesli soru gönderildi..." if has_audio else "Belge gönderildi...")
    live_prompt_box = st.empty()
    live_prompt_box.markdown(
        _render_live_user_card(preview_text, attachment_labels, now_str, "yanıt bekleniyor..."),
        unsafe_allow_html=True,
    )

    if has_audio and selected_provider == "ollama":
        st.warning("Yerel Ollama modu ses kaydını doğrudan desteklemiyor. Sesli soru için sağ üstten Gemini veya Mock seçebilirsin.")
        return

    spinner_text = (
        "Ses kaydı analiz ediliyor..."
        if has_audio
        else (
            f"{PROVIDER_LABELS[selected_provider]} + OCR doğrulama çalışıyor..."
            if has_imgs and use_ocr
            else f"{PROVIDER_LABELS[selected_provider]} yanıt hazırlıyor..."
        )
    )

    with st.spinner(spinner_text):
        try:
            # --- 1. SESLİ GİRDİ AKIŞI ---
            if has_audio:
                prepared_audio, audio_info = _prepare_wav_audio(audio_bytes)
                if not audio_info.get("ok", True):
                    st.session_state.last_audio_debug = {
                        "bytes": audio_bytes,
                        "mime": audio_mime,
                        "warn": True,
                        "message": audio_info.get("reason", "Ses kaydı okunamadı."),
                        "stats": audio_info.get("stats", ""),
                    }
                    st.warning(audio_info.get("reason", "Ses kaydı okunamadı."))
                    if audio_info.get("stats"):
                        st.caption(f"Ses teşhisi: {audio_info['stats']}")
                    st.audio(audio_bytes, format=audio_mime)
                    return

                st.session_state.last_audio_debug = {
                    "bytes": prepared_audio,
                    "mime": audio_mime,
                    "warn": False,
                    "message": None,
                    "stats": audio_info.get("stats", ""),
                }

                mode_guide = (
                    VISION_MODE_INSTRUCTIONS.get(selected_mode, "")
                    if has_imgs
                    else TEXT_MODE_INSTRUCTIONS.get(selected_mode, TEXT_MODE_INSTRUCTIONS["Serbest Analiz"])
                )
                prompt_parts = [mode_guide] if mode_guide else []

                if selected_provider == "mock":
                    transcript = user_text or "Sesli soru (Mock simülasyon)"
                    smart_title = "Sesli Soru Testi"
                    answer = "Mock sağlayıcısı aktif olduğu için ses içeriği simüle edildi. Gerçek ses analizi için sağ üstten **Gemini** seçebilirsin."
                    from_cache = False
                else:
                    if is_first_turn:
                        prompt_parts.append("Yanıtının 1. satırına en fazla 4-5 kelimelik kısa Türkçe başlık yaz: '[BAŞLIK: Kısa Konu]'")
                    prompt_parts.append(
                        "Ekteki ses kaydı Türkçe konuşma içerir. Önce ses kaydında SADECE gerçekten duyduğun sözleri yaz: "
                        "'[TRANSKRİPT: ...]'. Eğer ses kaydı boşsa, sadece gürültüyse veya konuşma net anlaşılmıyorsa "
                        "ASLA kendi kendine soru uydurma; tam olarak '[TRANSKRİPT: ANLAŞILAMADI]' yaz ve yanıt verme."
                    )
                    prompt_parts.append("Konuşma net anlaşılıyorsa bir alt satırdan itibaren doğrudan soruya Türkçe yanıt ver.")
                    if history_context:
                        prompt_parts.append(history_context)
                    if user_text:
                        prompt_parts.append(f"Ek yazılı not: {user_text}")
                    raw_answer = _generate_with_audio_gemini(
                        audio_bytes=prepared_audio,
                        mime_type=audio_mime,
                        prompt_text="\n\n".join(prompt_parts),
                        images=images_to_send,
                    )
                    smart_title, transcript_found, answer = _extract_transcript_and_title(raw_answer)

                    if transcript_found and "anlasilamadi" in _normalize_tr(transcript_found):
                        msg_warn = (
                            "Ses kaydındaki konuşma net anlaşılamadı (uydurma yanıt engellendi). "
                            "Aşağıdaki oynatıcıdan kaydınızı dinleyip tarayıcı mikrofon seçiminizi kontrol edin."
                        )
                        st.session_state.last_audio_debug["warn"] = True
                        st.session_state.last_audio_debug["message"] = msg_warn
                        st.warning(msg_warn)
                        st.audio(prepared_audio, format=audio_mime)
                        return

                    transcript = transcript_found or user_text or "Sesli soru"
                    from_cache = False

                provisional_title = _build_fallback_title(transcript)
                ensure_session(session_id, provisional_title, selected_mode)
                if is_first_turn:
                    update_session_title(session_id, smart_title if smart_title else provisional_title)

                display_user_text = f"{user_text}\n({transcript})" if (user_text and user_text != transcript) else transcript
                st.session_state.messages.append({"role": "user", "content": display_user_text, "attachments": attachment_labels, "timestamp": now_str})
                save_message(session_id=session_id, role="user", content=display_user_text, attachments=attachment_labels, timestamp=now_str)

                verification = _smart_verify_with_ocr(images_to_send, answer) if (has_imgs and use_ocr) else None
                assistant_msg = {
                    "role": "assistant",
                    "content": answer,
                    "verification": verification,
                    "provider": selected_provider,
                    "timestamp": now_str,
                    "from_cache": from_cache,
                }
                st.session_state.messages.append(assistant_msg)
                save_message(
                    session_id=session_id,
                    role="assistant",
                    content=answer,
                    verification=verification,
                    provider=selected_provider,
                    timestamp=now_str,
                    from_cache=from_cache,
                )
                st.session_state._box_cache_key = None
                return

            # --- 2. YAZILI & GÖRSEL/PDF AKIŞI ---
            provisional_title = _build_fallback_title(user_text)
            ensure_session(session_id, provisional_title, selected_mode)
            if is_first_turn:
                update_session_title(session_id, provisional_title)

            st.session_state.messages.append({"role": "user", "content": user_text, "attachments": attachment_labels, "timestamp": now_str})
            save_message(session_id=session_id, role="user", content=user_text, attachments=attachment_labels, timestamp=now_str)

            if has_imgs and selected_mode == "Belge & Tablo" and selected_provider == "gemini":
                active_idx = min(st.session_state.active_img_idx, len(images_to_send) - 1)
                target_images = [images_to_send[active_idx]]
                cache_key = compute_cache_key("gemini", selected_mode, user_text, target_images)
                cached = get_cached_response(cache_key) if use_cache else None

                if cached:
                    result_dict = json.loads(cached["response_text"])
                    from_cache = True
                else:
                    result = extract_structured_data(target_images[0], user_text)
                    result_dict = result.model_dump()
                    from_cache = False
                    if use_cache:
                        set_cached_response(
                            cache_key,
                            "gemini",
                            selected_mode,
                            json.dumps(result_dict, ensure_ascii=False),
                            is_json=True,
                        )

                if is_first_turn:
                    update_session_title(session_id, _pick_extraction_title(result_dict, provisional_title))

                verification = _smart_verify_with_ocr(target_images, json.dumps(result_dict, ensure_ascii=False)) if use_ocr else None
                assistant_msg = {
                    "role": "assistant",
                    "content": result_dict.get("ozet", ""),
                    "extraction": result_dict,
                    "verification": verification,
                    "provider": "gemini",
                    "timestamp": now_str,
                    "from_cache": from_cache,
                }
                st.session_state.messages.append(assistant_msg)
                save_message(
                    session_id=session_id,
                    role="assistant",
                    content=result_dict.get("ozet", ""),
                    extraction=result_dict,
                    verification=verification,
                    provider="gemini",
                    timestamp=now_str,
                    from_cache=from_cache,
                )
            else:
                cache_key = compute_cache_key(selected_provider, selected_mode, user_text, images_to_send, history_context)
                cached = get_cached_response(cache_key) if use_cache else None

                if cached:
                    answer = cached["response_text"]
                    from_cache = True
                else:
                    mode_guide = VISION_MODE_INSTRUCTIONS.get(
                        selected_mode,
                        "Yalnızca görselde açıkça görülen alanları maddeler veya tablo halinde çıkar.",
                    ) if has_imgs else TEXT_MODE_INSTRUCTIONS.get(selected_mode, TEXT_MODE_INSTRUCTIONS["Serbest Analiz"])

                    prompt_parts = [mode_guide]
                    if is_first_turn and selected_provider != "mock":
                        prompt_parts.append(
                            "ÖNEMLİ: Yanıtının en ilk satırına bu sohbetin konusunu özetleyen en fazla 4-5 kelimelik, "
                            "kısa, noktasız, Türkçe bir başlık yaz. Format tam olarak '[BAŞLIK: Kısa Konu]' şeklinde olsun. "
                            "Hemen alt satırdan itibaren asıl yanıtını ver."
                        )
                    if history_context:
                        prompt_parts.append(history_context)
                    prompt_parts.append(f"Kullanıcı Mesajı: {user_text}")
                    provider = get_provider(selected_provider)
                    raw_answer = provider.generate("\n\n".join(prompt_parts), images_to_send)

                    smart_title, answer = _extract_smart_title(raw_answer)
                    if is_first_turn:
                        update_session_title(session_id, smart_title if smart_title else provisional_title)

                    from_cache = False
                    if use_cache:
                        set_cached_response(cache_key, selected_provider, selected_mode, answer, is_json=False)

                verification = _smart_verify_with_ocr(images_to_send, answer) if (has_imgs and use_ocr) else None
                assistant_msg = {
                    "role": "assistant",
                    "content": answer,
                    "verification": verification,
                    "provider": selected_provider,
                    "timestamp": now_str,
                    "from_cache": from_cache,
                }
                st.session_state.messages.append(assistant_msg)
                save_message(
                    session_id=session_id,
                    role="assistant",
                    content=answer,
                    verification=verification,
                    provider=selected_provider,
                    timestamp=now_str,
                    from_cache=from_cache,
                )

            st.session_state._box_cache_key = None
        except Exception as e:
            st.error(f"Yanıt alınırken hata oluştu: {e}")


# --- SOL KENAR ÇUBUĞU ---
saved_sessions = list_sessions(limit=50)
current_session_title = next(
    (_clean_display_title(s["title"]) for s in saved_sessions if s["id"] == st.session_state.current_session_id),
    "Yeni Analiz",
)

with st.sidebar:
    st.markdown(
        '<div class="brand-wrap">'
        '<svg width="36" height="36" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg">'
        '<circle cx="18" cy="18" r="16" stroke="#10B981" stroke-opacity="0.45" stroke-width="1.4"/>'
        '<circle cx="18" cy="18" r="4.2" fill="#10B981"/>'
        '<circle cx="18" cy="7" r="2.2" fill="#34D399"/>'
        '<circle cx="27.5" cy="12.5" r="2.2" fill="#34D399"/>'
        '<circle cx="27.5" cy="23.5" r="2.2" fill="#34D399"/>'
        '<circle cx="18" cy="29" r="2.2" fill="#34D399"/>'
        '<circle cx="8.5" cy="23.5" r="2.2" fill="#34D399"/>'
        '<circle cx="8.5" cy="12.5" r="2.2" fill="#34D399"/>'
        '<path d="M18 13.8V9.2M21.6 15.9L25.5 13.7M21.6 20.1L25.5 22.3M18 22.2V26.8M14.4 20.1L10.5 22.3M14.4 15.9L10.5 13.7" stroke="#10B981" stroke-width="1.25" stroke-opacity="0.8"/>'
        '</svg>'
        '<div class="brand-text">'
        '<div class="brand-title">ÇokModlu AI</div>'
        '<div class="brand-sub">AI Analiz Stüdyosu</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    with st.container(key="new_chat_wrap"):
        if st.button("＋  Yeni Analiz", width="stretch"):
            start_new_chat()
            st.session_state.active_tab = "studio"
            st.rerun()

    st.markdown('<div class="sidebar-section-label">Son Oturumlar</div>', unsafe_allow_html=True)

    with st.container(key="sidebar_search"):
        search_q = st.text_input(
            "Oturum ara",
            placeholder="Oturum ara ve Enter'a bas...",
            label_visibility="collapsed",
            key="session_search_input",
        ).strip()

    filtered_sessions = [
        s for s in saved_sessions
        if not search_q or _normalize_tr(search_q) in _normalize_tr(s["title"])
    ][:12]

    with st.container(key="session_list"):
        if not filtered_sessions:
            st.caption("Eşleşen oturum bulunamadı." if search_q else "Henüz kayıtlı oturum yok.")
        else:
            for s in filtered_sessions:
                col_open, col_del = st.columns([6.8, 0.9], gap="small", vertical_alignment="center")
                is_current = s["id"] == st.session_state.current_session_id
                display_title = _clean_display_title(s["title"])
                if col_open.button(
                    display_title,
                    key=f"open_{s['id']}",
                    type="primary" if is_current else "secondary",
                    help=display_title,
                    width="stretch",
                ):
                    st.session_state.current_session_id = s["id"]
                    st.session_state.messages = get_session_messages(s["id"])
                    mapped_mode = LEGACY_MODE_MAP.get(s["mode"], s["mode"])
                    if mapped_mode in MODES:
                        st.session_state.selected_mode = mapped_mode
                    st.session_state.active_images = _load_session_images(s["id"])
                    st.session_state.active_img_idx = 0
                    st.session_state.is_generating = False
                    st.session_state.pending_request = None
                    st.session_state._box_cache_key = None
                    st.session_state._pdf_truncation_note = None
                    st.session_state.last_audio_debug = None
                    st.session_state.active_tab = "studio"
                    st.rerun()
                if col_del.button("×", key=f"del_{s['id']}", help="Oturumu sil"):
                    _delete_session_uploads(s["id"])
                    delete_session(s["id"])
                    if is_current:
                        start_new_chat()
                    st.rerun()

    with st.container(key="sidebar_settings"):
        with st.popover("⚙️  Ayarlar", width="stretch"):
            st.markdown("**Doğrulama ve Bellek**")
            st.toggle("Çift Kanallı OCR Doğrulama", key="use_ocr")
            st.toggle("Görselde OCR Çerçeveleri", key="show_boxes")
            st.toggle("Yanıt Önbelleği (0 Kota)", key="use_cache")
            st.divider()
            if st.button("Önbelleği Temizle", width="stretch"):
                clear_cache()
                st.toast("Yanıt önbelleği temizlendi.")
            if st.button("Tüm Oturumları Sil", width="stretch"):
                clear_all_sessions()
                start_new_chat()
                st.toast("Tüm oturum geçmişi temizlendi.")
                st.rerun()


# --- ÜST NAVİGASYON BAR ---
with st.container(key="topbar"):
    n1, n2, n3, n_spacer, n_provider = st.columns(
        [1.15, 0.92, 0.72, 3.65, 1.95], gap="small", vertical_alignment="center"
    )

    with n1:
        with st.container(key="nav_studio"):
            if st.button(
                "Analiz Stüdyosu",
                type="primary" if st.session_state.active_tab == "studio" else "secondary",
                width="content",
            ):
                st.session_state.active_tab = "studio"
                st.rerun()

    with n2:
        with st.container(key="nav_batch"):
            if st.button(
                "Toplu Belge",
                type="primary" if st.session_state.active_tab == "batch" else "secondary",
                width="content",
            ):
                st.session_state.active_tab = "batch"
                st.rerun()

    with n3:
        with st.container(key="nav_reports"):
            if st.button(
                "Raporlar",
                type="primary" if st.session_state.active_tab == "reports" else "secondary",
                width="content",
            ):
                st.session_state.active_tab = "reports"
                st.rerun()

    with n_provider:
        prov_label = PROVIDER_LABELS[st.session_state.selected_provider]
        ocr_tag = "Doğrulama Aktif" if st.session_state.use_ocr else "Tek Kanal"
        with st.container(key="provider_pill"):
            with st.popover(f"● {prov_label} • {ocr_tag}", width="content"):
                st.markdown("**Model Sağlayıcı**")
                options = ["gemini", "ollama", "mock"]
                chosen = st.radio(
                    "Model Sağlayıcı Seçimi",
                    options=options,
                    index=options.index(st.session_state.selected_provider),
                    format_func=lambda x: f"{PROVIDER_LABELS[x]}  —  {PROVIDER_NOTES[x]}",
                    key="provider_radio_widget",
                    label_visibility="collapsed",
                )
                if chosen != st.session_state.selected_provider:
                    st.session_state.selected_provider = chosen
                    st.rerun()
                st.caption("Bulut API + Ses için Gemini, çevrimdışı yerel model için Ollama, kotasız test için Mock seçebilirsin.")


# ==============================================================================
# SEKME 1: ANALİZ STÜDÜYOSU
# ==============================================================================
if st.session_state.active_tab == "studio":
    has_images = len(st.session_state.active_images) > 0
    has_messages = len(st.session_state.messages) > 0
    busy = bool(st.session_state.is_generating)

    # --- DURUM 1: İLK AÇILIŞ ---
    if not has_images and not has_messages:
        with st.container(key="hero_stage"):
            eyebrow_text = (
                "ÇİFT KANALLI DOĞRULAMA • AI + OCR"
                if st.session_state.use_ocr
                else "TEK KANAL • DOĞRUDAN MODEL YANITI"
            )
            eyebrow_cls = "hero-eyebrow" if st.session_state.use_ocr else "hero-eyebrow hero-eyebrow-muted"
            audio_hint = " veya mikrofonla sesli" if SUPPORTS_CHAT_AUDIO else ""
            st.markdown(
                f'<div class="hero-center">'
                f'<span class="{eyebrow_cls}">{eyebrow_text}</span>'
                f'<div class="hero-title">Sohbet edin veya belge yükleyin</div>'
                f'<div class="hero-sub">Aşağıdan yazarak{audio_hint} soru sorabilir ya da <b>＋</b> butonuyla görsel / PDF ekleyerek analiz başlatabilirsiniz.</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            hero_submission = st.chat_input(
                "Yanıt hazırlanıyor, lütfen bekleyin..." if busy else (
                    "Bir soru sorun, konuşun veya ＋ ile dosya ekleyin..." if SUPPORTS_CHAT_AUDIO else "Bir soru sorun veya ＋ ile dosya ekleyin..."
                ),
                **_chat_input_kwargs("hero_chat_input"),
            )

            st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

            with st.container(key="hero_controls"):
                m_col, aud_col, cam_col = st.columns([3.85, 0.90, 0.95], gap="small", vertical_alignment="center")
                with m_col:
                    picked = st.pills(
                        "Çalışma Modu",
                        options=MODES,
                        default=st.session_state.selected_mode,
                        key="hero_mode_pills",
                        label_visibility="collapsed",
                        disabled=busy,
                    )
                    if picked and picked != st.session_state.selected_mode:
                        st.session_state.selected_mode = picked

                with aud_col:
                    with st.container(key="hero_aud_wrap"):
                        render_voice_recorder_popover("hero")

                with cam_col:
                    with st.container(key="hero_cam_wrap"):
                        with st.popover("◎ Kamera", width="stretch", disabled=busy):
                            cam_shot = st.camera_input("Belge fotoğrafı çek", key="hero_cam")
                            if cam_shot is not None and st.button("Görüntüyü Kullan", width="stretch", disabled=busy):
                                try:
                                    img = prepare_uploaded_image(cam_shot)
                                    label = f"kamera_{datetime.now().strftime('%H%M%S')}.jpg"
                                    _persist_and_append_image(label, img)
                                    st.rerun()
                                except Exception as e:
                                    st.error(f"Kamera görüntüsü işlenemedi: {e}")

            st.markdown(
                '<div class="hero-footnote">Dosya zorunlu değil &nbsp;•&nbsp; Metin · Ses (WAV/MP3/M4A) · PNG · JPG · WEBP · PDF</div>',
                unsafe_allow_html=True,
            )

            if not busy:
                if hero_submission:
                    handle_chat_submission(hero_submission)
                elif st.session_state.pending_audio is not None:
                    aud_b, aud_m = st.session_state.pending_audio
                    st.session_state.pending_audio = None
                    _queue_request("", [], audio_bytes=aud_b, audio_mime=aud_m)

    # --- DURUM 2: METİN SOHBETİ & DOSYASIZ ESKİ OTURUM ---
    elif not has_images and has_messages:
        with st.container(key="history_only_wrap"):
            with st.container(border=True):
                top_h1, top_h_ren, top_h2 = st.columns([2.8, 0.9, 1.3], vertical_alignment="center")
                with top_h1:
                    st.markdown(
                        f'<div class="panel-kicker">SOHBET & ANALİZ</div>'
                        f'<div class="session-heading">{html.escape(current_session_title)}</div>',
                        unsafe_allow_html=True,
                    )
                with top_h_ren:
                    render_session_rename_popover(current_session_title, "hist_rename_input")
                with top_h2:
                    st.selectbox("Çalışma Modu", options=MODES, key="selected_mode", label_visibility="collapsed", disabled=busy)

                st.markdown('<hr class="panel-divider"/>', unsafe_allow_html=True)

                had_attachments = any(
                    bool(m.get("attachments")) and not any("ses kayd" in str(a).lower() for a in m.get("attachments", []))
                    for m in st.session_state.messages
                )
                if had_attachments:
                    st.markdown(
                        '<div class="legacy-file-notice">'
                        'Bu oturum kalıcı belge kaydetme özelliğinden önce oluşturulduğu için önceki dosya önizlemesi diskte bulunmuyor. '
                        'Aşağıdaki <b>＋</b> butonuyla belgeyi yeniden ekleyebilirsin; bundan sonraki tüm yüklemeler otomatik saklanır.'
                        '</div>',
                        unsafe_allow_html=True,
                    )

                render_messages_feed()
                st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

                hc_a, hc_b = st.columns([1.0, 4.2], gap="small", vertical_alignment="center")
                with hc_a:
                    with st.container(key="hero_aud_wrap"):
                        render_voice_recorder_popover("hist")
                with hc_b:
                    st.caption("Ön dinlemeli ses kaydı veya ses dosyası yüklemek için soldaki 🎤 Ses butonunu kullanabilirsiniz.")

                chat_submission = st.chat_input(
                    "Yanıt hazırlanıyor, lütfen bekleyin..." if busy else (
                        "Mesajınızı yazın, konuşun veya ＋ ile dosya ekleyin..." if SUPPORTS_CHAT_AUDIO else "Mesajınızı yazın veya ＋ ile dosya ekleyin..."
                    ),
                    **_chat_input_kwargs("history_chat_input"),
                )
                if not busy:
                    if chat_submission:
                        handle_chat_submission(chat_submission)
                    elif st.session_state.pending_audio is not None:
                        aud_b, aud_m = st.session_state.pending_audio
                        st.session_state.pending_audio = None
                        _queue_request("", [], audio_bytes=aud_b, audio_mime=aud_m)

    # --- DURUM 3: SPLIT-VIEW STÜDYO ---
    else:
        with st.container(key="split_controls"):
            sc_l, sc_r = st.columns([2.2, 1.8], vertical_alignment="center")
            with sc_l:
                st.markdown(
                    f'<div class="session-heading" style="margin:0; font-size:17px;">{html.escape(current_session_title)}</div>',
                    unsafe_allow_html=True,
                )
            with sc_r:
                layout_choice = st.pills(
                    "Panel Düzeni",
                    options=list(SPLIT_LAYOUTS.keys()),
                    default=st.session_state.split_layout,
                    key="split_layout_pills",
                    label_visibility="collapsed",
                )
                if layout_choice and layout_choice != st.session_state.split_layout:
                    st.session_state.split_layout = layout_choice
                    st.rerun()

        col_ratios = SPLIT_LAYOUTS.get(st.session_state.split_layout, [1.0, 1.0])
        left_col, right_col = st.columns(col_ratios, gap="large")

        latest_matched_nums = []
        for m in reversed(st.session_state.messages):
            if m["role"] == "assistant" and m.get("verification"):
                latest_matched_nums = m["verification"].get("matched_numbers") or []
                break

        with left_col:
            with st.container(border=True):
                active_imgs = st.session_state.active_images
                idx = min(st.session_state.active_img_idx, len(active_imgs) - 1)
                st.session_state.active_img_idx = idx
                current_item = active_imgs[idx]
                quality_info = assess_image_quality(current_item["image"])

                display_img = current_item["image"]
                drawn_count = 0
                if st.session_state.show_boxes and latest_matched_nums:
                    cache_tag = (idx, current_item["name"], tuple(latest_matched_nums), current_item["image"].size)
                    if st.session_state._box_cache_key != cache_tag:
                        boxed_img, drawn_count = draw_verification_boxes(display_img, latest_matched_nums)
                        st.session_state._box_cache_key = cache_tag
                        st.session_state._box_cache_val = (boxed_img, drawn_count)
                    display_img, drawn_count = st.session_state._box_cache_val

                lh1, lh_zoom, lh2 = st.columns([1.25, 0.95, 1.0], vertical_alignment="center")
                with lh1:
                    st.markdown('<div class="panel-kicker">GÖRSEL & BELGE</div>', unsafe_allow_html=True)
                with lh_zoom:
                    with st.container(key="zoom_btn"):
                        if st.button("🔍 Büyüt", key="btn_fullscreen_img", width="stretch"):
                            open_fullscreen_viewer(display_img, current_item["image"], current_item["name"])
                with lh2:
                    q_cls = f"q-{quality_info['level']}"
                    st.markdown(
                        f'<div style="text-align:right;"><span class="quality-pill {q_cls}">● {quality_info["sharpness"]} (%{quality_info["score"]})</span></div>',
                        unsafe_allow_html=True,
                    )

                st.markdown('<hr class="panel-divider"/>', unsafe_allow_html=True)

                if st.session_state._pdf_truncation_note:
                    st.caption(f"ℹ️ {st.session_state._pdf_truncation_note}")

                with st.container(key="img_preview_box", border=False):
                    st.image(display_img, width="stretch")

                meta_bits = []
                if len(active_imgs) == 1:
                    meta_bits.append(current_item["name"])
                if drawn_count > 0:
                    meta_bits.append(f"{drawn_count} alan doğrulandı")
                if quality_info["warning"]:
                    meta_bits.append(quality_info["warning"])
                if meta_bits:
                    st.caption(" • ".join(meta_bits))

                if len(active_imgs) > 1:
                    sel_idx = st.selectbox(
                        "Aktif görsel",
                        options=list(range(len(active_imgs))),
                        index=st.session_state.active_img_idx,
                        format_func=lambda i: f"{i + 1}/{len(active_imgs)} • {active_imgs[i]['name']}",
                        label_visibility="collapsed",
                    )
                    if sel_idx != st.session_state.active_img_idx:
                        st.session_state.active_img_idx = sel_idx
                        st.session_state._box_cache_key = None
                        st.rerun()

                with st.container(key="img_toolbar"):
                    t1, t2, t3, t4, t5 = st.columns(5, gap="small")
                    with t1:
                        if st.button("↻ Döndür", width="stretch", disabled=busy):
                            rotated = rotate_image_90(current_item["image"])
                            st.session_state.active_images[idx]["image"] = rotated
                            _update_persisted_working_image(idx, rotated)
                            st.session_state._box_cache_key = None
                            st.rerun()
                    with t2:
                        if st.button("◐ Kontrast", width="stretch", disabled=busy):
                            enhanced = enhance_contrast_clahe(current_item["image"])
                            st.session_state.active_images[idx]["image"] = enhanced
                            _update_persisted_working_image(idx, enhanced)
                            st.session_state._box_cache_key = None
                            st.toast("CLAHE kontrast iyileştirmesi uygulandı.")
                            st.rerun()
                    with t3:
                        if st.button("◉ Maskele", width="stretch", disabled=busy):
                            masked_img, count = _enhanced_mask_sensitive_info(current_item["image"])
                            st.session_state.active_images[idx]["image"] = masked_img
                            _update_persisted_working_image(idx, masked_img)
                            st.session_state._box_cache_key = None
                            st.toast(
                                f"{count} hassas alan gizlendi."
                                if count > 0
                                else "Maskelenecek hassas numara veya e-posta bulunamadı."
                            )
                            st.rerun()
                    with t4:
                        with st.popover("＋ Ekle", width="stretch", disabled=busy):
                            extra_file = st.file_uploader(
                                "Görsel veya PDF ekle",
                                type=["png", "jpg", "jpeg", "webp", "pdf"],
                                key="studio_extra_file",
                            )
                            if extra_file is not None and st.button("Ekle", width="stretch", disabled=busy):
                                try:
                                    added = add_uploaded_file_to_session(extra_file)
                                    st.toast(f"{len(added)} dosya eklendi.")
                                    st.rerun()
                                except Exception as e:
                                    st.error(f"Dosya okunamadı: {e}")
                    with t5:
                        with st.popover("◎ Kamera", width="stretch", disabled=busy):
                            cam_shot = st.camera_input("Fotoğraf çek", key="studio_cam")
                            if cam_shot is not None and st.button("Kullan", width="stretch", disabled=busy):
                                try:
                                    img = prepare_uploaded_image(cam_shot)
                                    label = f"kamera_{datetime.now().strftime('%H%M%S')}.jpg"
                                    _persist_and_append_image(label, img)
                                    st.rerun()
                                except Exception as e:
                                    st.error(f"Kamera görüntüsü işlenemedi: {e}")

                c_reset, c_clear = st.columns(2, gap="small")
                if c_reset.button("Orijinale Dön", key="reset_orig", width="stretch", disabled=busy):
                    orig_copy = current_item["original"].copy()
                    st.session_state.active_images[idx]["image"] = orig_copy
                    _update_persisted_working_image(idx, orig_copy)
                    st.session_state._box_cache_key = None
                    st.rerun()
                if c_clear.button("Görselleri Temizle", key="clear_all_imgs", width="stretch", disabled=busy):
                    st.session_state.active_images = []
                    st.session_state.active_img_idx = 0
                    st.session_state._box_cache_key = None
                    st.session_state._pdf_truncation_note = None
                    st.rerun()

        with right_col:
            with st.container(border=True):
                rh1, rh_ren, rh2 = st.columns([1.4, 0.85, 1.15], vertical_alignment="center")
                with rh1:
                    st.markdown('<div class="panel-kicker">ANALİZ & DOĞRULAMA</div>', unsafe_allow_html=True)
                with rh_ren:
                    if has_messages:
                        render_session_rename_popover(current_session_title, "studio_rename_input")
                with rh2:
                    st.selectbox("Çalışma Modu", options=MODES, key="selected_mode", label_visibility="collapsed", disabled=busy)

                st.markdown('<hr class="panel-divider"/>', unsafe_allow_html=True)

                if not has_messages:
                    st.markdown('<div class="analysis-h2">Belge hazır</div>', unsafe_allow_html=True)
                    st.markdown(
                        '<div class="analysis-sub">Hızlı bir aksiyon seçin veya aşağıdan yazılı / sesli sorunuzu gönderin.</div>',
                        unsafe_allow_html=True,
                    )
                    with st.container(key="ghost_actions"):
                        q1, q2, q3 = st.columns(3, gap="small")
                        if q1.button("Tabloyu Çıkar", width="stretch", disabled=busy):
                            st.session_state.selected_mode = "Belge & Tablo"
                            _queue_request("Belgedeki tüm önemli bilgileri ve alanları çıkar.", [])
                        if q2.button("Özet & Sorular", width="stretch", disabled=busy):
                            st.session_state.selected_mode = "Ders Notu"
                            _queue_request("Bu belgedeki temel başlıkları özetle ve 2 çalışma sorusu yaz.", [])
                        if q3.button("Görselleri Kıyasla", width="stretch", disabled=busy):
                            st.session_state.selected_mode = "Çoklu Karşılaştırma"
                            _queue_request("Yüklenen görseller arasındaki ortak noktaları ve farkları karşılaştır.", [])
                else:
                    render_messages_feed()

                st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
                sc_a, sc_b = st.columns([1.0, 3.8], gap="small", vertical_alignment="center")
                with sc_a:
                    with st.container(key="hero_aud_wrap"):
                        render_voice_recorder_popover("studio")
                with sc_b:
                    st.caption("Belge hakkında sesli sormak ve göndermeden önce dinlemek için 🎤 Ses butonunu kullanabilirsiniz.")

                chat_submission = st.chat_input(
                    "Yanıt hazırlanıyor, lütfen bekleyin..." if busy else (
                        "Sorunuzu yazın, konuşun veya ＋ ile dosya ekleyin..." if SUPPORTS_CHAT_AUDIO else "Sorunuzu yazın veya ＋ ile ek dosya yükleyin..."
                    ),
                    **_chat_input_kwargs("studio_chat_input"),
                )

        if not busy:
            if chat_submission:
                handle_chat_submission(chat_submission)
            elif st.session_state.pending_audio is not None:
                aud_b, aud_m = st.session_state.pending_audio
                st.session_state.pending_audio = None
                _queue_request("", [], audio_bytes=aud_b, audio_mime=aud_m)
            elif st.session_state.pending_prompt:
                pending = st.session_state.pending_prompt
                st.session_state.pending_prompt = None
                _queue_request(pending, [])


# ==============================================================================
# SEKME 2: TOPLU BELGE & TABLO BİRLEŞTİRME
# ==============================================================================
elif st.session_state.active_tab == "batch":
    with st.container(border=True):
        active_prov = st.session_state.selected_provider
        st.markdown('<div class="panel-kicker">TOPLU BELGE ÇIKARIMI</div>', unsafe_allow_html=True)
        st.markdown('<hr class="panel-divider"/>', unsafe_allow_html=True)
        st.markdown('<div class="analysis-h2">Çoklu Belge & Tablo Birleştirici</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="analysis-sub">Birden fazla fiş, kart veya PDF sayfası yükleyip <b>{PROVIDER_LABELS[active_prov]}</b> + OCR ile tek tabloda birleştirin ve dışa aktarmadan önce düzenleyin.</div>',
            unsafe_allow_html=True,
        )

        batch_files = st.file_uploader(
            "Belgeleri yükle (PNG, JPG, WEBP, PDF)",
            type=["png", "jpg", "jpeg", "webp", "pdf"],
            accept_multiple_files=True,
            key="batch_uploader",
        )

        batch_instruction = st.text_input(
            "Çıkarım yönergesi",
            value="Belgedeki tüm temel alanları ve sayısal değerleri çıkar.",
        )

        bc1, bc2, _ = st.columns([1.6, 0.9, 2.5], gap="small")
        run_batch = bc1.button("Tüm Belgeleri Analiz Et ve Birleştir", type="primary", disabled=not batch_files, width="stretch")
        if bc2.button("Tabloyu Temizle", disabled=st.session_state.batch_df is None, width="stretch"):
            st.session_state.batch_df = None
            st.session_state.batch_json = None
            st.rerun()

        if run_batch:
            all_rows = []
            all_json = []
            progress = st.progress(0.0)
            items_to_process = []

            for f in batch_files:
                if f.name.lower().endswith(".pdf"):
                    raw_b = f.getvalue()
                    total_p = _count_pdf_pages(raw_b)
                    if total_p is not None and total_p > MAX_PDF_PAGES:
                        st.warning(f"'{f.name}' ({total_p} sayfa) için ilk {MAX_PDF_PAGES} sayfa işlenecek.")
                    for p_lbl, p_img in pdf_bytes_to_images(raw_b, max_pages=MAX_PDF_PAGES):
                        items_to_process.append((f"{f.name} ({p_lbl})", p_img))
                else:
                    try:
                        items_to_process.append((f.name, prepare_uploaded_image(f)))
                    except Exception as e:
                        all_rows.append({"Kaynak Belge": f.name, "Belge Türü": "Hata", "Başlık": str(e)})

            reserved_cols = {"kaynak belge", "belge turu", "baslik", "ocr durumu"}
            for i, (doc_name, pil_img) in enumerate(items_to_process):
                try:
                    res = _extract_document_any_provider(pil_img, batch_instruction, active_prov, doc_name)
                    ver = _smart_verify_with_ocr([pil_img], json.dumps(res, ensure_ascii=False))
                    ocr_txt = ver.get("ocr_text", "")
                    all_json.append({"belge": doc_name, "saglayici": active_prov, "veri": res, "dogrulama": ver["confidence_label"]})

                    row = {
                        "Kaynak Belge": doc_name,
                        "Belge Türü": res.get("belge_turu", "-"),
                        "Başlık": res.get("baslik") or "-",
                        "OCR Durumu": ver.get("confidence_label", "-"),
                    }
                    for field in res.get("cikarilan_alanlar") or []:
                        raw_k = str(field.get("anahtar", "Alan")).strip()
                        if not raw_k or _normalize_tr(raw_k) in reserved_cols:
                            continue
                        val = field.get("deger", "")
                        badge, _ = _smart_ocr_check(str(val), ocr_txt)
                        row[raw_k] = f"{val} ({badge})" if badge != "—" else str(val)
                    all_rows.append(row)
                except Exception as e:
                    all_rows.append({"Kaynak Belge": doc_name, "Belge Türü": "Hata", "Başlık": str(e)})
                progress.progress((i + 1) / max(len(items_to_process), 1))

            st.session_state.batch_df = pd.DataFrame(all_rows).fillna("")
            st.session_state.batch_json = json.dumps(all_json, ensure_ascii=False, indent=2)
            st.success(f"{len(items_to_process)} belge ({PROVIDER_LABELS[active_prov]}) tek tabloda birleştirildi.")

        if st.session_state.batch_df is not None:
            st.caption("İpucu: Hücrelere çift tıklayıp hatalı değerleri dışa aktarmadan önce doğrudan düzeltebilirsin.")
            edited_batch = st.data_editor(
                st.session_state.batch_df,
                width="stretch",
                hide_index=True,
                num_rows="dynamic",
                key="batch_editor",
            )

            with st.container(key="export_row"):
                b1, b2, b3, _ = st.columns([1, 1, 1, 3], gap="small")
                b1.download_button(
                    "{ } JSON",
                    data=json.dumps(edited_batch.to_dict(orient="records"), ensure_ascii=False, indent=2),
                    file_name="toplu_belgeler.json",
                    mime="application/json",
                    key="dl_batch_json",
                    width="stretch",
                )
                b2.download_button(
                    "▤ CSV",
                    data=edited_batch.to_csv(index=False).encode("utf-8-sig"),
                    file_name="toplu_belgeler.csv",
                    mime="text/csv",
                    key="dl_batch_csv",
                    width="stretch",
                )
                b3.download_button(
                    "⊞ Excel",
                    data=dataframe_to_excel_bytes(edited_batch, "Toplu_Belgeler"),
                    file_name="toplu_belgeler.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key="dl_batch_xlsx",
                    width="stretch",
                )


# ==============================================================================
# SEKME 3: SİSTEM METRİKLERİ & HALÜSİNASYON RAPORLARI
# ==============================================================================
elif st.session_state.active_tab == "reports":
    stats = get_analytics_summary()

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Kayıtlı Oturum</div>'
            f'<div class="kpi-val">{stats["total_sessions"]}</div>'
            f'<div class="kpi-sub">SQLite Kalıcı Hafıza</div></div>',
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Toplam Analiz</div>'
            f'<div class="kpi-val">{stats["total_answers"]}</div>'
            f'<div class="kpi-sub">Önbellek Kaydı: {stats["cache_entries"]}</div></div>',
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Kota Tasarrufu</div>'
            f'<div class="kpi-val">%{stats["cache_rate"]}</div>'
            f'<div class="kpi-sub">{stats["cached_hits"]} yanıt önbellekten</div></div>',
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Çift Kanal Uyumu</div>'
            f'<div class="kpi-val">%{stats["ocr_rate"]}</div>'
            f'<div class="kpi-sub">{stats["ocr_verified"]} onaylı • {stats["ocr_warnings"]} uyarı</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)

    r_left, r_right = st.columns([0.85, 1.35], gap="large")

    with r_left:
        with st.container(border=True):
            st.markdown('<div class="panel-kicker">MOD KULLANIM DAĞILIMI</div>', unsafe_allow_html=True)
            st.markdown('<hr class="panel-divider"/>', unsafe_allow_html=True)
            if stats["mode_breakdown"]:
                df_modes = pd.DataFrame(stats["mode_breakdown"]).rename(
                    columns={"mode": "Mod", "adet": "Oturum Sayısı"}
                )
                st.dataframe(df_modes, width="stretch", hide_index=True)
            else:
                st.caption("Henüz oturum verisi oluşmadı.")

    with r_right:
        with st.container(border=True):
            rh_a, rh_b = st.columns([1.6, 1], vertical_alignment="center")
            with rh_a:
                st.markdown('<div class="panel-kicker">HALÜSİNASYON DEĞERLENDİRME RAPORU</div>', unsafe_allow_html=True)
            with rh_b:
                run_now = st.button(
                    f"▶ Testi Çalıştır ({PROVIDER_LABELS[st.session_state.selected_provider]})",
                    width="stretch",
                )

            st.markdown('<hr class="panel-divider"/>', unsafe_allow_html=True)

            if run_now:
                try:
                    from eval.run_eval import run_evaluation

                    with st.spinner("Tuzak ve olgusal test senaryoları çalıştırılıyor..."):
                        run_evaluation(st.session_state.selected_provider)
                    st.toast("EVAL_REPORT.md güncellendi.")
                    st.rerun()
                except Exception as e:
                    st.error(f"Değerlendirme çalıştırılamadı: {e}")

            report_path = os.path.join("eval", "EVAL_REPORT.md")
            if os.path.exists(report_path):
                with open(report_path, "r", encoding="utf-8") as f:
                    st.markdown(f.read())
            else:
                st.info("Henüz `eval/EVAL_REPORT.md` oluşturulmamış. Yukarıdaki **Testi Çalıştır** butonuna basarak canlı üretebilirsin.")


# ==============================================================================
# KUYRUK ÇALIŞTIRICI (BUTON KİLİDİNDEN SONRA İSTEĞİ İŞLER)
# ==============================================================================
if st.session_state.is_generating and st.session_state.pending_request is not None:
    req = st.session_state.pending_request
    st.session_state.pending_request = None
    try:
        process_user_request(
            user_text=req["user_text"],
            newly_attached_names=req["attached_names"],
            audio_bytes=req["audio_bytes"],
            audio_mime=req["audio_mime"],
        )
    finally:
        st.session_state.is_generating = False
        st.rerun()