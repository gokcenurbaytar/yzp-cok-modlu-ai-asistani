import html
import json
import os
import re
import shutil
import sqlite3
import tempfile
import uuid
from datetime import datetime
import pandas as pd
import streamlit as st
from PIL import Image

import src.database as db_module
from src.config import DEFAULT_PROVIDER
from src.image_utils import validate_and_prepare_image
from src.providers import get_provider
from src.extractor import extract_structured_data
from src.ocr_verifier import verify_with_ocr, run_ocr
from src.vision_tools import (
    pdf_bytes_to_images,
    assess_image_quality,
    rotate_image_90,
    enhance_contrast_clahe,
    mask_sensitive_info,
    draw_verification_boxes,
    check_field_in_ocr,
    compare_ocr_texts,
    dataframe_to_excel_bytes,
)
from src.database import (
    init_db,
    ensure_session,
    list_sessions,
    delete_session,
    save_message,
    get_session_messages,
    build_history_context,
    compute_cache_key,
    get_cached_response,
    set_cached_response,
    clear_cache,
    get_analytics_summary,
)

init_db()

UPLOADS_ROOT = os.path.join("data", "uploads")
os.makedirs(UPLOADS_ROOT, exist_ok=True)

st.set_page_config(
    page_title="ÇokModlu AI • AI Analiz Stüdyosu",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- YÜKSEK KONTRASTLI, HİZALI VE FERAH KOYU STÜDYO CSS ---
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        font-size: 15px;
    }

    /* <style> etiketinin oluşturduğu hayalet üst boşluğu sıfırla */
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

    /* Üst Streamlit header'ı yer kaplamasın */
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

    /* Sağ üstteki Deploy ve menü ikonlarını gizle */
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

    /* Ana çalışma alanı */
    body .stApp div[data-testid="stMainBlockContainer"],
    body .stApp .block-container {
        max-width: 100% !important;
        padding-top: 1.05rem !important;
        padding-bottom: 1.4rem !important;
        padding-left: 2.2rem !important;
        padding-right: 2.2rem !important;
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

    /* '<<' kapatma butonu */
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

    /* Sidebar kapalıyken '>>' butonunu sol üstte kompakt sabitle */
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

    /* Marka başlığı */
    .brand-wrap {
        display: flex;
        align-items: center;
        gap: 11px;
        margin: 0 0 1.25rem 0;
        padding: 0 2.55rem 0 2px;
        min-height: 38px;
    }
    .brand-wrap svg {
        flex-shrink: 0;
    }
    .brand-text {
        display: flex;
        flex-direction: column;
        justify-content: center;
        min-width: 0;
    }
    .brand-title {
        font-size: 20.5px;
        font-weight: 700;
        color: #FFFFFF;
        letter-spacing: -0.02em;
        line-height: 1.15;
        white-space: nowrap;
    }
    .brand-sub {
        font-size: 12.5px;
        font-weight: 500;
        color: #94A3B8;
        margin-top: 2px;
        line-height: 1.2;
        white-space: nowrap;
    }

    .sidebar-section-label {
        font-size: 11.5px;
        font-weight: 600;
        letter-spacing: 0.08em;
        color: #A8B3C5;
        text-transform: uppercase;
        margin: 1.35rem 0 0.5rem 6px;
    }

    /* Sidebar '+ Yeni Analiz' */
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
    .st-key-new_chat_wrap button p,
    .st-key-new_chat_wrap button span {
        color: #A7F3D0 !important;
    }
    .st-key-new_chat_wrap button:hover {
        background: rgba(16, 185, 129, 0.24) !important;
        border-color: #10B981 !important;
        color: #FFFFFF !important;
    }
    .st-key-new_chat_wrap button:hover p {
        color: #FFFFFF !important;
    }

    /* Sidebar oturum listesi */
    section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] > .st-key-session_list,
    section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"]:has(.st-key-session_list) {
        flex: 0 0 auto !important;
        width: 100% !important;
    }
    .st-key-session_list [data-testid="stHorizontalBlock"] {
        gap: 0.15rem !important;
        align-items: center !important;
    }
    .st-key-session_list [data-testid="stColumn"]:first-child,
    .st-key-session_list [data-testid="column"]:first-child,
    .st-key-session_list [data-testid="stColumn"]:last-child,
    .st-key-session_list [data-testid="column"]:last-child {
        padding-left: 0 !important;
        padding-right: 0 !important;
    }
    .st-key-session_list [data-testid="stColumn"]:first-child button,
    .st-key-session_list [data-testid="column"]:first-child button {
        background: transparent !important;
        border: 1px solid transparent !important;
        border-left: 2.5px solid transparent !important;
        color: #E2E8F0 !important;
        border-radius: 8px !important;
        font-size: 13.5px !important;
        font-weight: 400 !important;
        width: 100% !important;
        display: flex !important;
        justify-content: flex-start !important;
        text-align: left !important;
        padding: 0.44rem 0.35rem 0.44rem 0.5rem !important;
        min-height: 36px !important;
        opacity: 1 !important;
    }
    .st-key-session_list [data-testid="stColumn"]:first-child button > div,
    .st-key-session_list [data-testid="column"]:first-child button > div,
    .st-key-session_list [data-testid="stColumn"]:first-child [data-testid="stMarkdownContainer"],
    .st-key-session_list [data-testid="column"]:first-child [data-testid="stMarkdownContainer"] {
        width: 100% !important;
        text-align: left !important;
        overflow: hidden !important;
    }
    .st-key-session_list [data-testid="stColumn"]:first-child button p,
    .st-key-session_list [data-testid="column"]:first-child button p {
        width: 100% !important;
        text-align: left !important;
        color: #E2E8F0 !important;
        opacity: 1 !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
        white-space: nowrap !important;
        margin: 0 !important;
    }
    .st-key-session_list [data-testid="stColumn"]:first-child button:hover,
    .st-key-session_list [data-testid="column"]:first-child button:hover {
        background: rgba(255, 255, 255, 0.06) !important;
    }
    .st-key-session_list [data-testid="stColumn"]:first-child button:hover p {
        color: #FFFFFF !important;
    }
    .st-key-session_list [data-testid="stColumn"]:first-child button[kind="primary"],
    .st-key-session_list [data-testid="column"]:first-child button[kind="primary"] {
        background: rgba(16, 185, 129, 0.13) !important;
        border-left: 2.5px solid #10B981 !important;
        font-weight: 500 !important;
    }
    .st-key-session_list [data-testid="stColumn"]:first-child button[kind="primary"] p {
        color: #FFFFFF !important;
    }

    /* Silme (×) butonu */
    .st-key-session_list [data-testid="stColumn"]:last-child button,
    .st-key-session_list [data-testid="column"]:last-child button {
        background: transparent !important;
        border: none !important;
        border-radius: 7px !important;
        justify-content: center !important;
        opacity: 0.65 !important;
        padding: 0.2rem !important;
        min-height: 30px !important;
    }
    .st-key-session_list [data-testid="stColumn"]:last-child button p {
        color: #94A3B8 !important;
        font-size: 16px !important;
        margin: 0 !important;
    }
    .st-key-session_list [data-testid="stColumn"]:last-child button:hover {
        opacity: 1 !important;
        background: rgba(239, 68, 68, 0.16) !important;
    }
    .st-key-session_list [data-testid="stColumn"]:last-child button:hover p {
        color: #FCA5A5 !important;
    }

    /* Ayarlar bloğunu en alta sabitle */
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
    .st-key-sidebar_settings [data-testid="stPopover"] button span {
        color: #E2E8F0 !important;
    }
    .st-key-sidebar_settings [data-testid="stPopover"] button:hover {
        border-color: rgba(16, 185, 129, 0.48) !important;
        color: #FFFFFF !important;
    }

    /* --- ÜST BAR --- */
    .st-key-topbar {
        position: relative !important;
        z-index: 50 !important;
        border-bottom: 1px solid rgba(255, 255, 255, 0.09);
        padding-left: 2.3rem !important;
        padding-bottom: 0.45rem;
        margin-bottom: 1.25rem;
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
        padding: 0.42rem 0.25rem 0.62rem 0.25rem !important;
        min-height: 40px !important;
        box-shadow: none !important;
        opacity: 1 !important;
        white-space: nowrap !important;
    }
    .st-key-nav_studio button p,
    .st-key-nav_batch button p,
    .st-key-nav_reports button p {
        color: #CBD5E1 !important;
        opacity: 1 !important;
    }
    .st-key-nav_studio button:hover p,
    .st-key-nav_batch button:hover p,
    .st-key-nav_reports button:hover p {
        color: #FFFFFF !important;
    }
    .st-key-nav_studio button[kind="primary"],
    .st-key-nav_batch button[kind="primary"],
    .st-key-nav_reports button[kind="primary"] {
        font-weight: 600 !important;
        border-bottom: 2px solid #10B981 !important;
        background: transparent !important;
    }
    .st-key-nav_studio button[kind="primary"] p,
    .st-key-nav_batch button[kind="primary"] p,
    .st-key-nav_reports button[kind="primary"] p {
        color: #34D399 !important;
    }

    /* Sağ üst model seçici rozet */
    .st-key-provider_pill {
        display: flex !important;
        justify-content: flex-end !important;
        align-items: center !important;
    }
    .st-key-provider_pill [data-testid="stPopover"] {
        width: auto !important;
        display: inline-flex !important;
    }
    .st-key-provider_pill button[data-testid="stPopoverButton"],
    .st-key-provider_pill [data-testid="stPopover"] button {
        background: rgba(16, 185, 129, 0.11) !important;
        border: 1px solid rgba(16, 185, 129, 0.44) !important;
        color: #6EE7B7 !important;
        border-radius: 999px !important;
        font-size: 13.5px !important;
        font-weight: 500 !important;
        padding: 0.36rem 1.15rem !important;
        min-height: 36px !important;
        width: auto !important;
        cursor: pointer !important;
        white-space: nowrap !important;
        pointer-events: auto !important;
    }
    .st-key-provider_pill [data-testid="stPopover"] button p,
    .st-key-provider_pill [data-testid="stPopover"] button span {
        color: #6EE7B7 !important;
    }
    .st-key-provider_pill button[data-testid="stPopoverButton"]:hover,
    .st-key-provider_pill [data-testid="stPopover"] button:hover {
        background: rgba(16, 185, 129, 0.20) !important;
        border-color: #10B981 !important;
    }

    /* --- İLK AÇILIŞ: SADE KARŞILAMA EKRANI --- */
    .st-key-hero_stage {
        max-width: 760px;
        margin: 11vh auto 0 auto;
    }
    .st-key-hero_stage [data-testid="stSpinner"] {
        justify-content: center !important;
        margin-top: 1.1rem !important;
        color: #6EE7B7 !important;
    }
    .hero-eyebrow {
        display: inline-block;
        font-size: 12px;
        font-weight: 600;
        letter-spacing: 0.10em;
        color: #6EE7B7;
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.34);
        border-radius: 999px;
        padding: 5px 14px;
        margin-bottom: 1.1rem;
    }
    .hero-eyebrow-muted {
        color: #CBD5E1;
        background: rgba(255, 255, 255, 0.05);
        border-color: rgba(255, 255, 255, 0.14);
    }
    .hero-title {
        font-size: 40px;
        font-weight: 700;
        color: #FFFFFF;
        letter-spacing: -0.025em;
        line-height: 1.18;
        margin: 0 0 0.7rem 0;
        text-align: center;
    }
    .hero-sub {
        font-size: 16px;
        line-height: 1.6;
        color: #CBD5E1;
        margin: 0 auto 2rem auto;
        max-width: 560px;
        text-align: center;
    }
    .hero-center {
        text-align: center;
    }

    .st-key-hero_controls [data-testid="stPills"] {
        margin-bottom: 0 !important;
    }
    .st-key-hero_controls [data-testid="stButtonGroup"] button {
        font-size: 13.5px !important;
        min-height: 36px !important;
        height: 36px !important;
        color: #CBD5E1 !important;
        border-color: rgba(255, 255, 255, 0.14) !important;
    }
    .st-key-hero_cam_wrap [data-testid="stPopover"] button {
        background: rgba(255, 255, 255, 0.03) !important;
        border: 1px solid rgba(255, 255, 255, 0.14) !important;
        color: #E2E8F0 !important;
        border-radius: 999px !important;
        font-size: 13.5px !important;
        padding: 0 1rem !important;
        min-height: 36px !important;
        height: 36px !important;
        white-space: nowrap !important;
    }
    .st-key-hero_cam_wrap [data-testid="stPopover"] button p,
    .st-key-hero_cam_wrap [data-testid="stPopover"] button span {
        color: #E2E8F0 !important;
    }
    .st-key-hero_cam_wrap [data-testid="stPopover"] button:hover {
        border-color: rgba(16, 185, 129, 0.50) !important;
        color: #6EE7B7 !important;
    }

    .hero-footnote {
        font-size: 13px;
        color: #94A3B8;
        text-align: center;
        margin-top: 0.9rem;
    }

    /* Dosya yükleme alanı (Toplu Belge sekmesi) */
    [data-testid="stFileUploaderDropzone"] {
        background-color: #101623 !important;
        border: 1.5px dashed rgba(255, 255, 255, 0.20) !important;
        border-radius: 14px !important;
        padding: 1.6rem 1.4rem !important;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: rgba(16, 185, 129, 0.60) !important;
        background-color: #121B2C !important;
    }
    [data-testid="stFileUploaderDropzone"] small,
    [data-testid="stFileUploaderDropzone"] span {
        color: #CBD5E1 !important;
    }
    [data-testid="stFileUploaderDropzone"] button {
        background: rgba(16, 185, 129, 0.16) !important;
        border: 1px solid rgba(16, 185, 129, 0.48) !important;
        color: #A7F3D0 !important;
        border-radius: 9px !important;
        font-size: 14px !important;
        font-weight: 500 !important;
        padding: 0.42rem 1.05rem !important;
    }

    /* --- AKTİF SPLIT-VIEW & GEÇMİŞ KARTLARI --- */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #101622;
        border: 1px solid rgba(255, 255, 255, 0.09) !important;
        border-radius: 16px !important;
        padding: 0.7rem 1.05rem !important;
    }

    .st-key-img_preview_box {
        background-color: #0B101A !important;
        border: 1px solid rgba(255, 255, 255, 0.06) !important;
        border-radius: 12px !important;
        padding: 10px !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
    }
    .st-key-img_preview_box [data-testid="stImage"] {
        display: flex !important;
        justify-content: center !important;
        align-items: center !important;
        width: 100% !important;
    }
    .st-key-img_preview_box [data-testid="stImage"] img {
        max-height: 392px !important;
        width: auto !important;
        max-width: 100% !important;
        object-fit: contain !important;
        border-radius: 6px !important;
        margin: 0 auto !important;
    }

    .panel-kicker {
        font-size: 11.5px;
        font-weight: 600;
        letter-spacing: 0.08em;
        color: #94A3B8;
        text-transform: uppercase;
        line-height: 1.2;
    }
    .session-heading {
        font-size: 19px;
        font-weight: 600;
        color: #FFFFFF;
        letter-spacing: -0.015em;
        margin: 2px 0 0 0;
        line-height: 1.25;
    }
    .panel-divider {
        border: 0;
        border-top: 1px solid rgba(255, 255, 255, 0.08);
        margin: 0.5rem 0 0.85rem 0;
    }

    .quality-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 12.5px;
        font-weight: 500;
        padding: 4px 12px;
        border-radius: 999px;
        float: right;
    }
    .q-good { color: #6EE7B7; border: 1px solid rgba(16, 185, 129, 0.36); background: rgba(16, 185, 129, 0.10); }
    .q-warn { color: #FCD34D; border: 1px solid rgba(245, 158, 11, 0.38); background: rgba(245, 158, 11, 0.11); }
    .q-bad  { color: #FCA5A5; border: 1px solid rgba(239, 68, 68, 0.38);  background: rgba(239, 68, 68, 0.11); }

    .st-key-img_toolbar button,
    .st-key-img_toolbar [data-testid="stPopover"] button {
        background: rgba(255, 255, 255, 0.035) !important;
        border: 1px solid rgba(255, 255, 255, 0.11) !important;
        color: #E2E8F0 !important;
        border-radius: 10px !important;
        font-size: 12.5px !important;
        font-weight: 500 !important;
        min-height: 38px !important;
        padding: 0.3rem 0.35rem !important;
    }
    .st-key-img_toolbar button p {
        color: #E2E8F0 !important;
    }
    .st-key-img_toolbar button:hover,
    .st-key-img_toolbar [data-testid="stPopover"] button:hover {
        background: rgba(16, 185, 129, 0.12) !important;
        border-color: rgba(16, 185, 129, 0.44) !important;
        color: #6EE7B7 !important;
    }

    .analysis-h2 {
        font-size: 23px;
        font-weight: 600;
        color: #FFFFFF;
        letter-spacing: -0.015em;
        margin: 0 0 4px 0;
    }
    .analysis-sub {
        font-size: 14.5px;
        color: #CBD5E1;
        margin: 0 0 16px 0;
    }

    .verify-strip-ok {
        background: rgba(16, 185, 129, 0.11);
        border: 1px solid rgba(16, 185, 129, 0.38);
        color: #A7F3D0;
        border-radius: 10px;
        padding: 10px 14px;
        font-size: 13.5px;
        font-weight: 500;
        margin: 8px 0 14px 0;
    }
    .verify-strip-warn {
        background: rgba(245, 158, 11, 0.11);
        border: 1px solid rgba(245, 158, 11, 0.40);
        color: #FDE68A;
        border-radius: 10px;
        padding: 10px 14px;
        font-size: 13.5px;
        font-weight: 500;
        margin: 8px 0 14px 0;
    }
    .chat-meta-strip {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 12.5px;
        font-weight: 500;
        color: #CBD5E1;
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.11);
        border-radius: 999px;
        padding: 4px 12px;
        margin: 4px 0 12px 0;
    }

    /* Eski oturumlarda dosya bulunamadığında gösterilen sakin bilgi satırı */
    .legacy-file-notice {
        background: rgba(59, 130, 246, 0.08);
        border: 1px solid rgba(59, 130, 246, 0.25);
        color: #BFDBFE;
        border-radius: 10px;
        padding: 9px 14px;
        font-size: 13px;
        margin: 0 0 12px 0;
    }

    /* Kullanıcı mesajı & gruplanmış dosya rozeti */
    .user-q-card {
        background: rgba(255, 255, 255, 0.045);
        border: 1px solid rgba(255, 255, 255, 0.10);
        border-radius: 12px;
        padding: 12px 15px;
        margin: 6px 0 10px 0;
    }
    .user-q-text {
        font-size: 14.5px;
        color: #F8FAFC;
        line-height: 1.5;
    }
    .attach-row {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        margin-top: 8px;
    }
    .attach-chip {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        font-size: 12.5px;
        color: #93C5FD;
        background: rgba(59, 130, 246, 0.10);
        border: 1px solid rgba(59, 130, 246, 0.26);
        border-radius: 8px;
        padding: 3px 10px;
        word-break: break-all;
    }

    .studio-table {
        width: 100%;
        border-collapse: collapse;
        margin: 12px 0 18px 0;
        font-size: 14.5px;
    }
    .studio-table thead tr {
        background: rgba(255, 255, 255, 0.045);
        border-top: 1px solid rgba(255, 255, 255, 0.10);
        border-bottom: 1px solid rgba(255, 255, 255, 0.11);
    }
    .studio-table th {
        text-align: left;
        padding: 12px 14px;
        font-size: 13px;
        font-weight: 600;
        color: #CBD5E1;
    }
    .studio-table td {
        padding: 14px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.065);
        color: #F1F5F9;
        vertical-align: top;
    }
    .studio-table td.col-key {
        color: #E2E8F0;
        font-weight: 500;
        width: 30%;
    }
    .studio-table td.col-ocr-ok {
        color: #34D399;
        font-weight: 500;
        white-space: nowrap;
        width: 19%;
    }
    .studio-table td.col-ocr-muted {
        color: #A8B3C5;
        white-space: nowrap;
        width: 19%;
    }

    .st-key-ghost_actions button,
    [class*="st-key-export_row"] button {
        background: rgba(255, 255, 255, 0.035) !important;
        border: 1px solid rgba(255, 255, 255, 0.13) !important;
        color: #E2E8F0 !important;
        border-radius: 9px !important;
        font-size: 13.5px !important;
        font-weight: 500 !important;
        padding: 0.42rem 0.85rem !important;
        min-height: 38px !important;
    }
    .st-key-ghost_actions button p,
    [class*="st-key-export_row"] button p {
        color: #E2E8F0 !important;
    }
    .st-key-ghost_actions button:hover,
    [class*="st-key-export_row"] button:hover {
        border-color: rgba(16, 185, 129, 0.50) !important;
        color: #A7F3D0 !important;
        background: rgba(16, 185, 129, 0.10) !important;
    }

    .meta-line {
        font-size: 14px;
        color: #CBD5E1;
        margin-bottom: 10px;
    }
    .meta-line strong {
        color: #FFFFFF;
    }
    .summary-box {
        font-size: 14.5px;
        line-height: 1.65;
        color: #E2E8F0;
        margin-top: 12px;
    }
    .summary-box strong {
        color: #FFFFFF;
    }

    /* Rapor KPI kartları */
    .kpi-card {
        background: #101622;
        border: 1px solid rgba(255, 255, 255, 0.09);
        border-radius: 14px;
        padding: 20px 22px;
    }
    .kpi-label {
        font-size: 12px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: #A8B3C5;
        margin-bottom: 8px;
    }
    .kpi-val {
        font-size: 30px;
        font-weight: 700;
        color: #FFFFFF;
    }
    .kpi-sub {
        font-size: 13px;
        color: #6EE7B7;
        margin-top: 5px;
    }

    /* Tek sütunlu sohbet / geçmiş kartı */
    .st-key-history_only_wrap {
        max-width: 960px;
        margin: 0 auto;
    }

    [data-testid="stChatInput"] {
        background: #0D131F !important;
        border: 1px solid rgba(255, 255, 255, 0.15) !important;
        border-radius: 14px !important;
    }

    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p {
        color: #94A3B8 !important;
    }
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
    "gemini": "Google Bulut API • Yüksek doğruluk",
    "ollama": "Yerel / Çevrimdışı Açık Kaynak",
    "mock": "Kotasız Test Sağlayıcısı",
}


# --- KALICI DOSYA SAKLAMA (data/uploads/<session_id>/) ---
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
    path = os.path.join(sdir, "manifest.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


def _persist_and_append_image(label: str, pil_img: Image.Image):
    """Görseli hem aktif oturuma hem de data/uploads/<session_id>/ klasörüne kalıcı kaydeder."""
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
    """Döndürme / kontrast / maskeleme sonrası güncel görseli diske de yazar."""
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
    """Kayıtlı oturuma ait PDF/görsel sayfalarını diskten geri yükler."""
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


# --- AKILLI BAŞLIK, EK GRUPLAMA & RAPOR YARDIMCILARI ---
def _format_attachment_labels(attachments) -> list[str]:
    """Çok sayfalı PDF eklerini tekil tekrarlar yerine gruplanmış rozet listesi döndürür."""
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
    is_pdf = any(".pdf" in n.lower() for n in attached_names)
    if is_pdf:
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
            lines.append(
                f"\n> **Doğrulama:** {ver.get('confidence_label', '')} — {ver.get('summary', '')}"
            )
        lines.append("")
    return "\n".join(lines)


def update_session_title(session_id: str, new_title: str):
    clean = " ".join((new_title or "").strip().split()).strip("\"'`.,:;!()[] ")
    if not clean:
        return
    clean = clean[:56]
    try:
        with sqlite3.connect(db_module.DB_PATH) as conn:
            conn.execute(
                "UPDATE sessions SET title = ? WHERE id = ?",
                (clean, session_id),
            )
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
    if not raw_answer:
        return None, raw_answer
    lines = raw_answer.splitlines()
    first = lines[0].strip()
    m = re.match(
        r"^\*{0,2}\[?\s*BA[ŞS]LIK\s*:\s*([^\]\n*]+)\]?\*{0,2}\s*$",
        first,
        flags=re.IGNORECASE,
    )
    if m:
        title = m.group(1).strip().strip("\"'`.,:;!")
        rest = "\n".join(lines[1:]).lstrip()
        return (title if title else None), (rest if rest else raw_answer)

    m2 = re.match(r"^\s*\[BA[ŞS]LIK\s*:\s*([^\]]+)\]\s*", raw_answer, flags=re.IGNORECASE)
    if m2:
        title = m2.group(1).strip().strip("\"'`.,:;!")
        rest = raw_answer[m2.end():].lstrip()
        return (title if title else None), (rest if rest else raw_answer)

    return None, raw_answer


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
    if title:
        title = title[0].upper() + title[1:]
    return title or "Yeni Sohbet"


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
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def add_uploaded_file_to_session(uploaded_file) -> list[str]:
    added = []
    if uploaded_file.name.lower().endswith(".pdf"):
        pages = pdf_bytes_to_images(uploaded_file.getvalue(), max_pages=6)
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
    st.session_state._box_cache_key = None


def render_verification_strip(
    verification: dict | None,
    provider: str,
    timestamp: str,
    from_cache: bool,
    has_attachment: bool = True,
):
    cache_suffix = " • Önbellekten (0 Kota)" if from_cache else ""
    prov = (provider or "gemini").upper()
    if not verification:
        kind = "Tek Kanal Yanıt" if has_attachment else "Metin Yanıtı"
        st.markdown(
            f'<div class="chat-meta-strip">● {kind} • {prov} ({timestamp}){cache_suffix}</div>',
            unsafe_allow_html=True,
        )
        return

    status = verification.get("status", "verified")
    label = html.escape(verification.get("confidence_label", "Doğrulandı"))
    summary = html.escape(verification.get("summary", ""))
    cls = "verify-strip-warn" if status == "warning" else "verify-strip-ok"
    icon = "!" if status == "warning" else "✓"
    st.markdown(
        f'<div class="{cls}">{icon} {label} • {summary}{cache_suffix}</div>',
        unsafe_allow_html=True,
    )


def render_extraction_table(fields: list[dict], ocr_text: str):
    rows_html = []
    for f in fields:
        k = html.escape(str(f.get("anahtar", "")))
        v = html.escape(str(f.get("deger", "")))
        ocr_badge, is_ok = check_field_in_ocr(str(f.get("deger", "")), ocr_text)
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
            chips = _format_attachment_labels(msg.get("attachments"))
            last_user_had_attachment = len(chips) > 0
            chips_html = ""
            if chips:
                items = "".join(f'<span class="attach-chip">▤ {html.escape(c)}</span>' for c in chips)
                chips_html = f'<div class="attach-row">{items}</div>'
            st.markdown(
                f'<div class="user-q-card"><div class="user-q-text">{html.escape(msg["content"])}</div>{chips_html}</div>',
                unsafe_allow_html=True,
            )
        else:
            verification = msg.get("verification")
            ocr_text = (verification or {}).get("ocr_text", "")

            if msg.get("extraction"):
                data = msg["extraction"]
                st.markdown('<div class="analysis-h2">Analiz & Doğrulama</div>', unsafe_allow_html=True)
                st.markdown(
                    '<div class="analysis-sub">Görsel ve metin kanıtları çapraz incelendi</div>',
                    unsafe_allow_html=True,
                )

                render_verification_strip(
                    verification,
                    msg.get("provider", "gemini"),
                    msg.get("timestamp", ""),
                    msg.get("from_cache", False),
                    has_attachment=True,
                )

                b_tur = html.escape(str(data.get("belge_turu", "-")))
                b_baslik = html.escape(str(data.get("baslik") or "Belirtilmemiş"))
                st.markdown(
                    f'<div class="meta-line"><strong>Belge Türü:</strong> {b_tur} &nbsp;|&nbsp; <strong>Başlık:</strong> {b_baslik}</div>',
                    unsafe_allow_html=True,
                )

                fields = data.get("cikarilan_alanlar") or []
                csv_bytes = None
                excel_bytes = None
                if fields:
                    render_extraction_table(fields, ocr_text)
                    df_export = pd.DataFrame(
                        [
                            {
                                "Alan": f["anahtar"],
                                "Değer": f["deger"],
                                "OCR": check_field_in_ocr(str(f["deger"]), ocr_text)[0],
                            }
                            for f in fields
                        ]
                    )
                    csv_bytes = df_export.to_csv(index=False).encode("utf-8-sig")
                    excel_bytes = dataframe_to_excel_bytes(df_export, "Cikarim")

                json_str = json.dumps(data, ensure_ascii=False, indent=2)
                with st.container(key=f"export_row_{idx}"):
                    d1, d2, d3, _ = st.columns([1, 1, 1, 2.2], gap="small")
                    d1.download_button(
                        "{ } JSON",
                        data=json_str,
                        file_name="cikarim.json",
                        mime="application/json",
                        key=f"dl_json_{idx}",
                        use_container_width=True,
                    )
                    if csv_bytes is not None:
                        d2.download_button(
                            "▤ CSV",
                            data=csv_bytes,
                            file_name="cikarim.csv",
                            mime="text/csv",
                            key=f"dl_csv_{idx}",
                            use_container_width=True,
                        )
                    if excel_bytes is not None:
                        d3.download_button(
                            "⊞ Excel",
                            data=excel_bytes,
                            file_name="cikarim.xlsx",
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            key=f"dl_xlsx_{idx}",
                            use_container_width=True,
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
                render_verification_strip(
                    verification,
                    msg.get("provider", ""),
                    msg.get("timestamp", ""),
                    msg.get("from_cache", False),
                    has_attachment=last_user_had_attachment,
                )
                st.markdown(msg["content"])

            if ocr_text:
                with st.expander("Klasik OCR (Tesseract) Ham Kanıtı", expanded=False):
                    st.code(ocr_text, language="text")

    if (
        st.session_state.selected_mode == "Çoklu Karşılaştırma"
        and len(st.session_state.active_images) >= 2
    ):
        with st.expander("Satır Satır OCR Fark Karşılaştırması", expanded=False):
            ocr_a = run_ocr([st.session_state.active_images[0]["image"]]).get("text", "")
            ocr_b = run_ocr([st.session_state.active_images[1]["image"]]).get("text", "")
            diff_rows = compare_ocr_texts(ocr_a, ocr_b)
            if diff_rows:
                st.dataframe(pd.DataFrame(diff_rows), use_container_width=True, hide_index=True)
            else:
                st.caption("Karşılaştırılacak metin bulunamadı.")

    if st.session_state.messages:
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
        )


def process_user_request(user_text: str, newly_attached_names: list[str]):
    session_id = st.session_state.current_session_id
    selected_mode = st.session_state.selected_mode
    selected_provider = st.session_state.selected_provider
    use_ocr = st.session_state.use_ocr
    use_cache = st.session_state.use_cache

    images_to_send = [item["image"] for item in st.session_state.active_images]
    has_imgs = len(images_to_send) > 0
    is_first_turn = len(st.session_state.messages) == 0

    attachment_labels = (
        newly_attached_names
        if newly_attached_names
        else ([item["name"] for item in st.session_state.active_images] if has_imgs else [])
    )

    history_context = build_history_context(st.session_state.messages)
    provisional_title = _build_fallback_title(user_text)
    ensure_session(session_id, provisional_title, selected_mode)
    if is_first_turn:
        update_session_title(session_id, provisional_title)

    now_str = datetime.now().strftime("%H:%M")

    user_msg = {
        "role": "user",
        "content": user_text,
        "attachments": attachment_labels,
        "timestamp": now_str,
    }
    st.session_state.messages.append(user_msg)
    save_message(
        session_id=session_id,
        role="user",
        content=user_text,
        attachments=attachment_labels,
        timestamp=now_str,
    )

    spinner_text = (
        f"{PROVIDER_LABELS[selected_provider]} + OCR doğrulama çalışıyor..."
        if has_imgs and use_ocr
        else f"{PROVIDER_LABELS[selected_provider]} yanıt hazırlıyor..."
    )

    with st.spinner(spinner_text):
        try:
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
                    smart_title = (result_dict.get("baslik") or result_dict.get("belge_turu") or "").strip()
                    if len(smart_title) >= 3:
                        update_session_title(session_id, smart_title)

                verification = (
                    verify_with_ocr(target_images, json.dumps(result_dict, ensure_ascii=False))
                    if use_ocr
                    else None
                )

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
                cache_key = compute_cache_key(
                    selected_provider,
                    selected_mode,
                    user_text,
                    images_to_send,
                    history_context,
                )
                cached = get_cached_response(cache_key) if use_cache else None

                if cached:
                    answer = cached["response_text"]
                    from_cache = True
                else:
                    if has_imgs:
                        mode_guide = VISION_MODE_INSTRUCTIONS.get(
                            selected_mode,
                            "Yalnızca görselde açıkça görülen alanları maddeler veya tablo halinde çıkar.",
                        )
                    else:
                        mode_guide = TEXT_MODE_INSTRUCTIONS.get(
                            selected_mode,
                            TEXT_MODE_INSTRUCTIONS["Serbest Analiz"],
                        )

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
                    full_prompt = "\n\n".join(prompt_parts)

                    provider = get_provider(selected_provider)
                    raw_answer = provider.generate(full_prompt, images_to_send)

                    smart_title, answer = _extract_smart_title(raw_answer)
                    if is_first_turn:
                        update_session_title(
                            session_id,
                            smart_title if smart_title else provisional_title,
                        )

                    from_cache = False
                    if use_cache:
                        set_cached_response(
                            cache_key,
                            selected_provider,
                            selected_mode,
                            answer,
                            is_json=False,
                        )

                verification = (
                    verify_with_ocr(images_to_send, answer)
                    if (has_imgs and use_ocr)
                    else None
                )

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
            st.rerun()
        except Exception as e:
            st.error(f"Yanıt alınırken hata oluştu: {e}")


# --- SESSION STATE ---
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
    st.session_state.selected_provider = (
        DEFAULT_PROVIDER if DEFAULT_PROVIDER in PROVIDER_LABELS else "gemini"
    )
if "use_ocr" not in st.session_state:
    st.session_state.use_ocr = True
if "use_cache" not in st.session_state:
    st.session_state.use_cache = True
if "show_boxes" not in st.session_state:
    st.session_state.show_boxes = True
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None
if "batch_df" not in st.session_state:
    st.session_state.batch_df = None
if "batch_json" not in st.session_state:
    st.session_state.batch_json = None
if "_box_cache_key" not in st.session_state:
    st.session_state._box_cache_key = None
if "_box_cache_val" not in st.session_state:
    st.session_state._box_cache_val = None


# --- SOL KENAR ÇUBUĞU ---
saved_sessions = list_sessions(limit=12)
current_session_title = next(
    (s["title"] for s in saved_sessions if s["id"] == st.session_state.current_session_id),
    "Kayıtlı Oturum",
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
        if st.button("＋  Yeni Analiz", use_container_width=True):
            start_new_chat()
            st.session_state.active_tab = "studio"
            st.rerun()

    st.markdown('<div class="sidebar-section-label">Son Oturumlar</div>', unsafe_allow_html=True)

    with st.container(key="session_list"):
        if not saved_sessions:
            st.caption("Henüz kayıtlı oturum yok.")
        else:
            for s in saved_sessions:
                col_open, col_del = st.columns([6.8, 0.9], gap="small", vertical_alignment="center")
                is_current = s["id"] == st.session_state.current_session_id
                prefix = "● " if is_current else ""
                if col_open.button(
                    f"{prefix}{s['title']}",
                    key=f"open_{s['id']}",
                    type="primary" if is_current else "secondary",
                    help=s["title"],
                    use_container_width=True,
                ):
                    st.session_state.current_session_id = s["id"]
                    st.session_state.messages = get_session_messages(s["id"])
                    mapped_mode = LEGACY_MODE_MAP.get(s["mode"], s["mode"])
                    if mapped_mode in MODES:
                        st.session_state.selected_mode = mapped_mode
                    # Diskte kayıtlı belgeleri/PDF sayfalarını otomatik geri yükle
                    st.session_state.active_images = _load_session_images(s["id"])
                    st.session_state.active_img_idx = 0
                    st.session_state._box_cache_key = None
                    st.session_state.active_tab = "studio"
                    st.rerun()
                if col_del.button("×", key=f"del_{s['id']}", help="Oturumu sil"):
                    _delete_session_uploads(s["id"])
                    delete_session(s["id"])
                    if is_current:
                        start_new_chat()
                    st.rerun()

    with st.container(key="sidebar_settings"):
        with st.popover("⚙️  Ayarlar", use_container_width=True):
            st.markdown("**Doğrulama ve Bellek**")
            st.toggle("Çift Kanallı OCR Doğrulama", key="use_ocr")
            st.toggle("Görselde OCR Çerçeveleri", key="show_boxes")
            st.toggle("Yanıt Önbelleği (0 Kota)", key="use_cache")
            st.divider()
            if st.button("Önbelleği Temizle", use_container_width=True):
                clear_cache()
                st.toast("Yanıt önbelleği temizlendi.")
            if st.button("Tüm Oturumları Sil", use_container_width=True):
                clear_all_sessions()
                start_new_chat()
                st.toast("Tüm oturum geçmişi temizlendi.")
                st.rerun()


# --- ÜST NAVİGASYON BAR ---
with st.container(key="topbar"):
    n1, n2, n3, n_spacer, n_provider = st.columns(
        [1.15, 0.9, 0.78, 3.6, 1.9], gap="small", vertical_alignment="center"
    )

    with n1:
        with st.container(key="nav_studio"):
            if st.button(
                "Analiz Stüdyosu",
                type="primary" if st.session_state.active_tab == "studio" else "secondary",
                use_container_width=True,
            ):
                st.session_state.active_tab = "studio"
                st.rerun()

    with n2:
        with st.container(key="nav_batch"):
            if st.button(
                "Toplu Belge",
                type="primary" if st.session_state.active_tab == "batch" else "secondary",
                use_container_width=True,
            ):
                st.session_state.active_tab = "batch"
                st.rerun()

    with n3:
        with st.container(key="nav_reports"):
            if st.button(
                "Raporlar",
                type="primary" if st.session_state.active_tab == "reports" else "secondary",
                use_container_width=True,
            ):
                st.session_state.active_tab = "reports"
                st.rerun()

    with n_provider:
        prov_label = PROVIDER_LABELS[st.session_state.selected_provider]
        ocr_tag = "Doğrulama Aktif" if st.session_state.use_ocr else "Tek Kanal"
        with st.container(key="provider_pill"):
            with st.popover(f"● {prov_label} • {ocr_tag}", use_container_width=False):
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
                st.caption(
                    "Bulut API için Gemini, çevrimdışı yerel model için Ollama, kotasız test için Mock seçebilirsin."
                )


# ==============================================================================
# SEKME 1: ANALİZ STÜDYOSU
# ==============================================================================
if st.session_state.active_tab == "studio":
    has_images = len(st.session_state.active_images) > 0
    has_messages = len(st.session_state.messages) > 0

    # --- DURUM 1: İLK AÇILIŞ ---
    if not has_images and not has_messages:
        with st.container(key="hero_stage"):
            eyebrow_text = (
                "ÇİFT KANALLI DOĞRULAMA • AI + OCR"
                if st.session_state.use_ocr
                else "TEK KANAL • DOĞRUDAN MODEL YANITI"
            )
            eyebrow_cls = "hero-eyebrow" if st.session_state.use_ocr else "hero-eyebrow hero-eyebrow-muted"
            st.markdown(
                f'<div class="hero-center">'
                f'<span class="{eyebrow_cls}">{eyebrow_text}</span>'
                f'<div class="hero-title">Sohbet edin veya belge yükleyin</div>'
                f'<div class="hero-sub">Doğrudan aşağıdan yazarak sohbet edebilir ya da <b>＋</b> butonuyla görsel / PDF ekleyerek analiz başlatabilirsiniz.</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            hero_submission = st.chat_input(
                "Bir soru sorun veya ＋ ile dosya ekleyin...",
                accept_file="multiple",
                file_type=["png", "jpg", "jpeg", "webp", "pdf"],
                key="hero_chat_input",
            )

            st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

            with st.container(key="hero_controls"):
                m_col, cam_col = st.columns([4.45, 1.05], gap="small", vertical_alignment="center")
                with m_col:
                    picked = st.pills(
                        "Çalışma Modu",
                        options=MODES,
                        default=st.session_state.selected_mode,
                        key="hero_mode_pills",
                        label_visibility="collapsed",
                    )
                    if picked and picked != st.session_state.selected_mode:
                        st.session_state.selected_mode = picked

                with cam_col:
                    with st.container(key="hero_cam_wrap"):
                        with st.popover("◎ Kamera", use_container_width=True):
                            cam_shot = st.camera_input("Belge fotoğrafı çek", key="hero_cam")
                            if cam_shot is not None and st.button("Görüntüyü Kullan", use_container_width=True):
                                try:
                                    img = prepare_uploaded_image(cam_shot)
                                    label = f"kamera_{datetime.now().strftime('%H%M%S')}.jpg"
                                    _persist_and_append_image(label, img)
                                    st.rerun()
                                except Exception as e:
                                    st.error(f"Kamera görüntüsü işlenemedi: {e}")

            st.markdown(
                '<div class="hero-footnote">Dosya zorunlu değil &nbsp;•&nbsp; PNG · JPG · WEBP · PDF desteklenir</div>',
                unsafe_allow_html=True,
            )

            if hero_submission:
                attached_names = []
                if hero_submission.files:
                    for f in hero_submission.files:
                        try:
                            attached_names.extend(add_uploaded_file_to_session(f))
                        except Exception as e:
                            st.error(f"'{f.name}' işlenemedi: {e}")
                user_text = (hero_submission.text or "").strip()
                if not user_text and attached_names:
                    user_text = _build_default_upload_prompt(
                        attached_names, st.session_state.selected_mode
                    )
                if user_text:
                    process_user_request(user_text, attached_names)

    # --- DURUM 2: METİN SOHBETİ & DOSYASIZ ESKİ OTURUM (KART İÇİNDE DERLİ TOPLU) ---
    elif not has_images and has_messages:
        with st.container(key="history_only_wrap"):
            with st.container(border=True):
                top_h1, top_h2 = st.columns([3.2, 1.3], vertical_alignment="center")
                with top_h1:
                    st.markdown(
                        f'<div class="panel-kicker">SOHBET & ANALİZ</div>'
                        f'<div class="session-heading">{html.escape(current_session_title)}</div>',
                        unsafe_allow_html=True,
                    )
                with top_h2:
                    st.selectbox(
                        "Çalışma Modu",
                        options=MODES,
                        key="selected_mode",
                        label_visibility="collapsed",
                    )

                st.markdown('<hr class="panel-divider"/>', unsafe_allow_html=True)

                had_attachments = any(bool(m.get("attachments")) for m in st.session_state.messages)
                if had_attachments:
                    st.markdown(
                        '<div class="legacy-file-notice">'
                        'Bu oturum kalıcı belge kaydetme özelliğinden önce oluşturulduğu için önceki dosya önizlemesi diskte bulunmuyor. '
                        'Aşağıdaki <b>＋</b> butonuyla belgeyi yeniden ekleyebilirsin; bundan sonraki tüm yüklemeler otomatik saklanır.'
                        '</div>',
                        unsafe_allow_html=True,
                    )

                render_messages_feed()
                st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

                chat_submission = st.chat_input(
                    "Mesajınızı yazın veya ＋ ile görsel / PDF ekleyin...",
                    accept_file="multiple",
                    file_type=["png", "jpg", "jpeg", "webp", "pdf"],
                    key="history_chat_input",
                )

                if chat_submission:
                    attached_names = []
                    if chat_submission.files:
                        for f in chat_submission.files:
                            try:
                                attached_names.extend(add_uploaded_file_to_session(f))
                            except Exception as e:
                                st.error(f"'{f.name}' işlenemedi: {e}")
                    user_text = (chat_submission.text or "").strip()
                    if not user_text and attached_names:
                        user_text = _build_default_upload_prompt(
                            attached_names, st.session_state.selected_mode
                        )
                    if user_text:
                        process_user_request(user_text, attached_names)
                    elif attached_names:
                        st.rerun()

    # --- DURUM 3: AKTİF SPLIT-VIEW STÜDYO ---
    else:
        left_col, right_col = st.columns([0.96, 1.04], gap="large")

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

                lh1, lh2 = st.columns([1.4, 1], vertical_alignment="center")
                with lh1:
                    st.markdown('<div class="panel-kicker">GÖRSEL & ANALİZ</div>', unsafe_allow_html=True)
                with lh2:
                    q_cls = f"q-{quality_info['level']}"
                    st.markdown(
                        f'<span class="quality-pill {q_cls}">● {quality_info["sharpness"]} (%{quality_info["score"]})</span>',
                        unsafe_allow_html=True,
                    )

                st.markdown('<hr class="panel-divider"/>', unsafe_allow_html=True)

                display_img = current_item["image"]
                drawn_count = 0
                if st.session_state.show_boxes and latest_matched_nums:
                    cache_tag = (idx, current_item["name"], tuple(latest_matched_nums), current_item["image"].size)
                    if st.session_state._box_cache_key != cache_tag:
                        boxed_img, drawn_count = draw_verification_boxes(
                            display_img, latest_matched_nums
                        )
                        st.session_state._box_cache_key = cache_tag
                        st.session_state._box_cache_val = (boxed_img, drawn_count)
                    display_img, drawn_count = st.session_state._box_cache_val

                with st.container(key="img_preview_box", height=420, border=False):
                    st.image(display_img, use_container_width=True)

                meta_bits = [current_item["name"]]
                if drawn_count > 0:
                    meta_bits.append(f"{drawn_count} alan doğrulandı")
                if quality_info["warning"]:
                    meta_bits.append(quality_info["warning"])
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
                        if st.button("↻ Döndür", use_container_width=True):
                            rotated = rotate_image_90(current_item["image"])
                            st.session_state.active_images[idx]["image"] = rotated
                            _update_persisted_working_image(idx, rotated)
                            st.session_state._box_cache_key = None
                            st.rerun()
                    with t2:
                        if st.button("◐ Kontrast", use_container_width=True):
                            enhanced = enhance_contrast_clahe(current_item["image"])
                            st.session_state.active_images[idx]["image"] = enhanced
                            _update_persisted_working_image(idx, enhanced)
                            st.session_state._box_cache_key = None
                            st.toast("CLAHE kontrast iyileştirmesi uygulandı.")
                            st.rerun()
                    with t3:
                        if st.button("◉ Maskele", use_container_width=True):
                            masked_img, count = mask_sensitive_info(current_item["image"])
                            st.session_state.active_images[idx]["image"] = masked_img
                            _update_persisted_working_image(idx, masked_img)
                            st.session_state._box_cache_key = None
                            st.toast(
                                f"{count} hassas alan gizlendi."
                                if count > 0
                                else "Maskelenecek uzun numara veya e-posta bulunamadı."
                            )
                            st.rerun()
                    with t4:
                        with st.popover("＋ PDF / Ekle", use_container_width=True):
                            extra_file = st.file_uploader(
                                "Görsel veya PDF ekle",
                                type=["png", "jpg", "jpeg", "webp", "pdf"],
                                key="studio_extra_file",
                            )
                            if extra_file is not None and st.button("Ekle", use_container_width=True):
                                try:
                                    added = add_uploaded_file_to_session(extra_file)
                                    st.toast(f"{len(added)} dosya eklendi.")
                                    st.rerun()
                                except Exception as e:
                                    st.error(f"Dosya okunamadı: {e}")
                    with t5:
                        with st.popover("◎ Kamera", use_container_width=True):
                            cam_shot = st.camera_input("Fotoğraf çek", key="studio_cam")
                            if cam_shot is not None and st.button("Kullan", use_container_width=True):
                                try:
                                    img = prepare_uploaded_image(cam_shot)
                                    label = f"kamera_{datetime.now().strftime('%H%M%S')}.jpg"
                                    _persist_and_append_image(label, img)
                                    st.rerun()
                                except Exception as e:
                                    st.error(f"Kamera görüntüsü işlenemedi: {e}")

                c_reset, c_clear = st.columns(2, gap="small")
                if c_reset.button("Orijinale Dön", key="reset_orig", use_container_width=True):
                    orig_copy = current_item["original"].copy()
                    st.session_state.active_images[idx]["image"] = orig_copy
                    _update_persisted_working_image(idx, orig_copy)
                    st.session_state._box_cache_key = None
                    st.rerun()
                if c_clear.button("Görselleri Temizle", key="clear_all_imgs", use_container_width=True):
                    st.session_state.active_images = []
                    st.session_state.active_img_idx = 0
                    st.session_state._box_cache_key = None
                    st.rerun()

        with right_col:
            with st.container(border=True):
                rh1, rh2 = st.columns([1.45, 1], vertical_alignment="center")
                with rh1:
                    st.markdown(
                        '<div class="panel-kicker">ANALİZ & ÇAPRAZ DOĞRULAMA</div>',
                        unsafe_allow_html=True,
                    )
                with rh2:
                    st.selectbox(
                        "Çalışma Modu",
                        options=MODES,
                        key="selected_mode",
                        label_visibility="collapsed",
                    )

                st.markdown('<hr class="panel-divider"/>', unsafe_allow_html=True)

                feed_height = 515 if len(st.session_state.active_images) > 1 else 470
                feed = st.container(height=feed_height, border=False)
                with feed:
                    if not has_messages:
                        st.markdown('<div class="analysis-h2">Görsel hazır</div>', unsafe_allow_html=True)
                        st.markdown(
                            '<div class="analysis-sub">Hızlı bir aksiyon seçin veya aşağıya kendi sorunuzu yazın.</div>',
                            unsafe_allow_html=True,
                        )
                        with st.container(key="ghost_actions"):
                            q1, q2, q3 = st.columns(3, gap="small")
                            if q1.button("Tabloyu Çıkar", use_container_width=True):
                                st.session_state.selected_mode = "Belge & Tablo"
                                st.session_state.pending_prompt = "Belgedeki tüm önemli bilgileri ve alanları çıkar."
                                st.rerun()
                            if q2.button("Özet & Sorular", use_container_width=True):
                                st.session_state.selected_mode = "Ders Notu"
                                st.session_state.pending_prompt = "Bu belgedeki temel başlıkları özetle ve 2 çalışma sorusu yaz."
                                st.rerun()
                            if q3.button("Görselleri Kıyasla", use_container_width=True):
                                st.session_state.selected_mode = "Çoklu Karşılaştırma"
                                st.session_state.pending_prompt = "Yüklenen görseller arasındaki ortak noktaları ve farkları karşılaştır."
                                st.rerun()
                    else:
                        render_messages_feed()

                chat_submission = st.chat_input(
                    "Sorunuzu yazın veya ＋ ile ek dosya yükleyin...",
                    accept_file="multiple",
                    file_type=["png", "jpg", "jpeg", "webp", "pdf"],
                    key="studio_chat_input",
                )

        user_text = None
        newly_attached_names = []

        if chat_submission:
            if chat_submission.files:
                for f in chat_submission.files:
                    try:
                        newly_attached_names.extend(add_uploaded_file_to_session(f))
                    except Exception as e:
                        st.error(f"'{f.name}' işlenemedi: {e}")

            user_text = (chat_submission.text or "").strip()
            if not user_text and newly_attached_names:
                user_text = _build_default_upload_prompt(
                    newly_attached_names, st.session_state.selected_mode
                )
        elif st.session_state.pending_prompt:
            user_text = st.session_state.pending_prompt
            st.session_state.pending_prompt = None

        if user_text:
            process_user_request(user_text, newly_attached_names)


# ==============================================================================
# SEKME 2: TOPLU BELGE & TABLO BİRLEŞTİRME
# ==============================================================================
elif st.session_state.active_tab == "batch":
    with st.container(border=True):
        st.markdown('<div class="panel-kicker">TOPLU BELGE ÇIKARIMI</div>', unsafe_allow_html=True)
        st.markdown('<hr class="panel-divider"/>', unsafe_allow_html=True)
        st.markdown('<div class="analysis-h2">Çoklu Belge & Tablo Birleştirici</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="analysis-sub">Birden fazla fiş, kart veya PDF sayfası yükleyip tek bir doğrulanmış Excel/CSV tablosunda birleştirin.</div>',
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

        if st.button("Tüm Belgeleri Analiz Et ve Birleştir", type="primary", disabled=not batch_files):
            all_rows = []
            all_json = []
            progress = st.progress(0.0)
            items_to_process = []

            for f in batch_files:
                if f.name.lower().endswith(".pdf"):
                    for p_lbl, p_img in pdf_bytes_to_images(f.getvalue(), max_pages=5):
                        items_to_process.append((f"{f.name} ({p_lbl})", p_img))
                else:
                    items_to_process.append((f.name, prepare_uploaded_image(f)))

            for i, (doc_name, pil_img) in enumerate(items_to_process):
                try:
                    res = extract_structured_data(pil_img, batch_instruction).model_dump()
                    ver = verify_with_ocr([pil_img], json.dumps(res, ensure_ascii=False))
                    ocr_txt = ver.get("ocr_text", "")
                    all_json.append({"belge": doc_name, "veri": res, "dogrulama": ver["confidence_label"]})

                    row = {
                        "Kaynak Belge": doc_name,
                        "Belge Türü": res.get("belge_turu", "-"),
                        "Başlık": res.get("baslik") or "-",
                        "OCR Durumu": ver.get("confidence_label", "-"),
                    }
                    for field in res.get("cikarilan_alanlar") or []:
                        val = field["deger"]
                        badge, _ = check_field_in_ocr(str(val), ocr_txt)
                        row[field["anahtar"]] = f"{val} ({badge})" if badge != "—" else val
                    all_rows.append(row)
                except Exception as e:
                    all_rows.append({"Kaynak Belge": doc_name, "Belge Türü": "Hata", "Başlık": str(e)})
                progress.progress((i + 1) / max(len(items_to_process), 1))

            st.session_state.batch_df = pd.DataFrame(all_rows)
            st.session_state.batch_json = json.dumps(all_json, ensure_ascii=False, indent=2)
            st.success(f"{len(items_to_process)} belge tek tabloda birleştirildi.")

        if st.session_state.batch_df is not None:
            st.dataframe(st.session_state.batch_df, use_container_width=True, hide_index=True)

            with st.container(key="export_row"):
                b1, b2, b3, _ = st.columns([1, 1, 1, 3], gap="small")
                b1.download_button(
                    "{ } JSON",
                    data=st.session_state.batch_json or "[]",
                    file_name="toplu_belgeler.json",
                    mime="application/json",
                    use_container_width=True,
                )
                b2.download_button(
                    "▤ CSV",
                    data=st.session_state.batch_df.to_csv(index=False).encode("utf-8-sig"),
                    file_name="toplu_belgeler.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
                b3.download_button(
                    "⊞ Excel",
                    data=dataframe_to_excel_bytes(st.session_state.batch_df, "Toplu_Belgeler"),
                    file_name="toplu_belgeler.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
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
                st.dataframe(df_modes, use_container_width=True, hide_index=True)
            else:
                st.caption("Henüz oturum verisi oluşmadı.")

    with r_right:
        with st.container(border=True):
            rh_a, rh_b = st.columns([1.6, 1], vertical_alignment="center")
            with rh_a:
                st.markdown(
                    '<div class="panel-kicker">HALÜSİNASYON DEĞERLENDİRME RAPORU</div>',
                    unsafe_allow_html=True,
                )
            with rh_b:
                run_now = st.button(
                    f"▶ Testi Çalıştır ({PROVIDER_LABELS[st.session_state.selected_provider]})",
                    use_container_width=True,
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
                st.info(
                    "Henüz `eval/EVAL_REPORT.md` oluşturulmamış. Yukarıdaki **Testi Çalıştır** butonuna basarak canlı üretebilirsin."
                )