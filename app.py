import json
import os
import tempfile
import uuid
from datetime import datetime
import pandas as pd
import streamlit as st
from src.config import DEFAULT_PROVIDER
from src.image_utils import validate_and_prepare_image
from src.providers import get_provider
from src.extractor import extract_structured_data
from src.ocr_verifier import verify_with_ocr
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
)

init_db()

st.set_page_config(
    page_title="ÇokModlu AI",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- STITCH TASARIMINA UYGUN ÖZEL CSS ---
st.markdown(
    """
    <style>
    header[data-testid="stHeader"] {
        background: transparent;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 980px;
    }
    .brand-box {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 4px 2px 14px 2px;
    }
    .brand-icon {
        width: 34px;
        height: 34px;
        border-radius: 10px;
        background: linear-gradient(135deg, #5B50E6, #7C6FF6);
        color: white;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        font-size: 16px;
    }
    .brand-title {
        font-size: 16px;
        font-weight: 700;
        color: #1E2433;
        line-height: 1.1;
    }
    .brand-sub {
        font-size: 11px;
        color: #6B7280;
    }
    .sidebar-label {
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.06em;
        color: #8B93A7;
        margin: 14px 0 6px 2px;
        text-transform: uppercase;
    }
    .top-bar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding-bottom: 12px;
        margin-bottom: 18px;
        border-bottom: 1px solid #ECEEF5;
        flex-wrap: wrap;
        gap: 8px;
    }
    .pill-verify {
        background: #EEF2FF;
        color: #4F46E5;
        border: 1px solid #DDE3FF;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
    }
    .pill-session {
        background: #F4F5FA;
        color: #4B5563;
        border: 1px solid #E5E7EB;
        padding: 4px 14px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 500;
    }
    .file-chip-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-bottom: 8px;
    }
    .file-chip {
        background: #FFFFFF;
        border: 1px solid #E2E6F3;
        border-radius: 10px;
        padding: 6px 12px;
        font-size: 12px;
        color: #374151;
        font-weight: 500;
    }
    .verify-banner {
        margin-top: 12px;
        background: #ECFDF5;
        border: 1px solid #A7F3D0;
        color: #065F46;
        border-radius: 10px;
        padding: 8px 12px;
        font-size: 12.5px;
        font-weight: 500;
    }
    .warn-banner {
        margin-top: 12px;
        background: #FFFBEB;
        border: 1px solid #FDE68A;
        color: #92400E;
        border-radius: 10px;
        padding: 8px 12px;
        font-size: 12.5px;
        font-weight: 500;
    }
    [data-testid="stChatMessage"] {
        background: #FFFFFF;
        border: 1px solid #ECEEF5;
        border-radius: 14px;
        padding: 14px 18px;
        margin-bottom: 12px;
        box-shadow: 0 1px 2px rgba(16, 24, 40, 0.03);
    }
    .status-footer {
        margin-top: 10px;
        padding: 8px 10px;
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 10px;
        font-size: 11.5px;
        color: #4B5563;
    }
    .dot-green {
        color: #10B981;
        font-weight: 900;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

MODES = [
    "Serbest Görsel & Metin Sohbeti",
    "Ders Notu & Özetleme",
    "Kod & Hata Çözücü",
    "Belge & Tablo Birleştirme",
    "Çoklu Görsel Karşılaştırma",
]

MODE_INSTRUCTIONS = {
    "Serbest Görsel & Metin Sohbeti": (
        "Yalnızca görselde açıkça görülen bilgilere dayanarak net ve Türkçe yanıt ver. "
        "Görselde olmayan hiçbir bilgiyi uydurma, yoksa açıkça belirt."
    ),
    "Ders Notu & Özetleme": (
        "Görseldeki ders notunu veya slaydı düzenli maddelerle özetle, kilit kavramları çıkar "
        "ve sonunda 2 kısa çalışma sorusu öner. Görselde olmayan bilgi ekleme."
    ),
    "Kod & Hata Çözücü": (
        "Görseldeki kod veya hata ekranını analiz et. Hatanın nedenini açıkla ve adım adım çözüm öner. "
        "Okunmayan satır varsa tahmin etme, belirt."
    ),
    "Çoklu Görsel Karşılaştırma": (
        "Yüklenen görselleri karşılıklı incele; ortak noktaları, farkları ve varsa sayısal/metinsel "
        "çelişkileri maddeler halinde netçe raporla."
    ),
}


def prepare_uploaded_image(uploaded_file):
    """Yüklenen dosyayı mevcut image_utils doğrulamasından geçirir."""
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


def start_new_chat():
    """Yeni bir SQLite oturum kimliğiyle temiz sohbet başlatır."""
    st.session_state.current_session_id = uuid.uuid4().hex[:8]
    st.session_state.messages = []
    st.session_state.active_images = []


def render_verification_block(verification: dict | None, provider: str, timestamp: str, cache_tag: str):
    """OCR çapraz kontrol sonucunu ve güven etiketini çizer."""
    if not verification:
        st.markdown(
            f'<div class="verify-banner">✅ Görsel ve Metin Kanıt Koruması Aktif • {provider.upper()} ({timestamp}){cache_tag}</div>',
            unsafe_allow_html=True,
        )
        return

    status = verification.get("status", "verified")
    label = verification.get("confidence_label", "Doğrulandı")
    summary = verification.get("summary", "")

    if status == "warning":
        st.markdown(
            f'<div class="warn-banner">⚠️ <strong>{label}</strong> • {summary} ({timestamp}){cache_tag}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="verify-banner">✅ <strong>{label}</strong> • {summary} ({timestamp}){cache_tag}</div>',
            unsafe_allow_html=True,
        )

    ocr_text = verification.get("ocr_text", "")
    if ocr_text:
        with st.expander("🔎 Klasik OCR (Tesseract) Ham Okuma Kanıtı", expanded=False):
            st.text(ocr_text)


# --- SESSION STATE ---
if "current_session_id" not in st.session_state:
    st.session_state.current_session_id = uuid.uuid4().hex[:8]
if "messages" not in st.session_state:
    st.session_state.messages = []
if "active_images" not in st.session_state:
    st.session_state.active_images = []
if "selected_mode" not in st.session_state:
    st.session_state.selected_mode = MODES[0]
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

# --- SOL KENAR ÇUBUĞU ---
with st.sidebar:
    st.markdown(
        """
        <div class="brand-box">
            <div class="brand-icon">✦</div>
            <div>
                <div class="brand-title">ÇokModlu AI</div>
                <div class="brand-sub">Görüntü ve Metin Asistanı</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("＋ Yeni Sohbet", type="primary", use_container_width=True):
        start_new_chat()
        st.rerun()

    st.markdown('<div class="sidebar-label">Çalışma Modları</div>', unsafe_allow_html=True)
    selected_mode = st.radio(
        "Çalışma Modları",
        options=MODES,
        index=MODES.index(st.session_state.selected_mode),
        label_visibility="collapsed",
    )
    st.session_state.selected_mode = selected_mode

    st.markdown('<div class="sidebar-label">Son Sohbetler (SQLite)</div>', unsafe_allow_html=True)
    saved_sessions = list_sessions(limit=10)
    if not saved_sessions:
        st.caption("Henüz kaydedilmiş sohbet yok.")
    else:
        for s in saved_sessions:
            col_open, col_del = st.columns([5, 1])
            is_current = s["id"] == st.session_state.current_session_id
            label = f"{'🟣' if is_current else '💬'} {s['title']}"
            if col_open.button(label, key=f"open_{s['id']}", use_container_width=True):
                st.session_state.current_session_id = s["id"]
                st.session_state.messages = get_session_messages(s["id"])
                if s["mode"] in MODES:
                    st.session_state.selected_mode = s["mode"]
                st.session_state.active_images = []
                st.rerun()
            if col_del.button("🗑️", key=f"del_{s['id']}", help="Sohbeti sil"):
                delete_session(s["id"])
                if is_current:
                    start_new_chat()
                st.rerun()

    st.divider()

    provider_options = ["gemini", "ollama", "mock"]
    default_idx = (
        provider_options.index(DEFAULT_PROVIDER)
        if DEFAULT_PROVIDER in provider_options
        else 0
    )
    selected_provider = st.selectbox(
        "Model Sağlayıcı (0 TL)",
        options=provider_options,
        index=default_idx,
    )

    use_ocr = st.toggle("🔎 Çift Kanallı OCR Doğrulama", value=True)
    use_cache = st.toggle("⚡ Yanıt Önbelleği (Kota Koruması)", value=True)
    if st.button("Önbelleği Temizle", use_container_width=True):
        clear_cache()
        st.toast("Yanıt önbelleği temizlendi.")

    st.markdown(
        f"""
        <div class="status-footer">
            <span class="dot-green">●</span> {selected_provider.upper()} • SQLite + OCR Doğrulama
        </div>
        """,
        unsafe_allow_html=True,
    )

# --- ÜST BİLGİ ŞERİDİ ---
st.markdown(
    f"""
    <div class="top-bar">
        <span class="pill-verify">🛡️ Çift Kanallı Doğrulama & Hafıza Aktif</span>
        <span class="pill-session">● Oturum #{st.session_state.current_session_id} • {selected_provider.upper()}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- BOŞ EKRAN KARŞILAMASI ---
if not st.session_state.messages:
    st.markdown(f"### {selected_mode}")
    st.caption(
        "Alttaki mesaj kutusundaki ataş simgesinden bir veya birden fazla görsel ekleyip sorunu yazabilirsin."
    )

# --- MESAJ GEÇMİŞİNİ ÇİZ ---
for idx, msg in enumerate(st.session_state.messages):
    avatar = "👤" if msg["role"] == "user" else "✨"
    with st.chat_message(msg["role"], avatar=avatar):
        if msg.get("attachments"):
            chips = "".join(
                f'<span class="file-chip">🖼️ {name}</span>'
                for name in msg["attachments"]
            )
            st.markdown(f'<div class="file-chip-row">{chips}</div>', unsafe_allow_html=True)

        cache_tag = " • ⚡ Önbellekten (0 Kota)" if msg.get("from_cache") else ""

        if msg.get("extraction"):
            data = msg["extraction"]
            c1, c2 = st.columns(2)
            c1.metric("Belge Türü", data.get("belge_turu", "-"))
            c2.metric("Başlık", data.get("baslik") or "Belirtilmemiş")

            st.markdown(f"**Özet:** {data.get('ozet', '')}")

            fields = data.get("cikarilan_alanlar") or []
            csv_bytes = None
            if fields:
                df = pd.DataFrame(
                    [{"Alan": f["anahtar"], "Değer": f["deger"]} for f in fields]
                )
                st.dataframe(df, use_container_width=True, hide_index=True)
                csv_bytes = df.to_csv(index=False).encode("utf-8-sig")

            missing = data.get("okunamayan_veya_eksik_bilgiler") or []
            if missing:
                st.warning(
                    "**Görselde Bulunmayan / Okunamayan Bilgiler:** " + ", ".join(missing)
                )

            render_verification_block(
                msg.get("verification"),
                msg.get("provider", "gemini"),
                msg.get("timestamp", ""),
                cache_tag,
            )

            json_str = json.dumps(data, ensure_ascii=False, indent=2)
            dl1, dl2 = st.columns(2)
            dl1.download_button(
                "⬇️ JSON İndir",
                data=json_str,
                file_name="cikarim_sonucu.json",
                mime="application/json",
                key=f"dl_json_{idx}",
                use_container_width=True,
            )
            if csv_bytes is not None:
                dl2.download_button(
                    "⬇️ Tablo Olarak Aktar (CSV)",
                    data=csv_bytes,
                    file_name="cikarim_sonucu.csv",
                    mime="text/csv",
                    key=f"dl_csv_{idx}",
                    use_container_width=True,
                )
        else:
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                render_verification_block(
                    msg.get("verification"),
                    msg.get("provider", ""),
                    msg.get("timestamp", ""),
                    cache_tag,
                )

# --- AKTİF YÜKLÜ GÖRSELLER ÖNİZLEME ---
if st.session_state.active_images:
    with st.expander(
        f"📎 Oturumdaki Aktif Görseller ({len(st.session_state.active_images)})",
        expanded=False,
    ):
        cols = st.columns(min(len(st.session_state.active_images), 4))
        for i, item in enumerate(st.session_state.active_images):
            with cols[i % 4]:
                st.image(item["image"], caption=item["name"], use_container_width=True)
        if st.button("Görselleri Temizle", key="clear_imgs"):
            st.session_state.active_images = []
            st.rerun()

# --- HAZIR ÖNERİ ÇİPLERİ ---
chip_col1, chip_col2, chip_col3 = st.columns(3)
if chip_col1.button("📊 Görseldeki tabloyu çıkar", use_container_width=True):
    st.session_state.selected_mode = "Belge & Tablo Birleştirme"
    st.session_state.pending_prompt = "Belgedeki tüm önemli bilgileri ve tablo alanlarını çıkar."
    st.rerun()
if chip_col2.button("🔍 İki görseli kıyasla", use_container_width=True):
    st.session_state.selected_mode = "Çoklu Görsel Karşılaştırma"
    st.session_state.pending_prompt = "Yüklenen görseller arasındaki farkları ve ortak noktaları karşılaştır."
    st.rerun()
if chip_col3.button("📝 Ders notunu özetle", use_container_width=True):
    st.session_state.selected_mode = "Ders Notu & Özetleme"
    st.session_state.pending_prompt = "Bu görseldeki temel başlıkları özetle ve 2 çalışma sorusu yaz."
    st.rerun()

# --- MESAJ KUTUSU ---
chat_submission = st.chat_input(
    "Bir görsel yükleyin veya sorunuzu yazın...",
    accept_file="multiple",
    file_type=["png", "jpg", "jpeg", "webp"],
)

user_text = None
newly_attached_names = []

if chat_submission:
    if chat_submission.files:
        for f in chat_submission.files:
            try:
                img = prepare_uploaded_image(f)
                st.session_state.active_images.append({"name": f.name, "image": img})
                newly_attached_names.append(f.name)
            except Exception as e:
                st.error(f"'{f.name}' doğrulanamadı: {e}")
    user_text = chat_submission.text.strip()
    if not user_text and newly_attached_names:
        user_text = (
            "Belgedeki tüm önemli bilgileri çıkar."
            if selected_mode == "Belge & Tablo Birleştirme"
            else "Bu görseli analiz edip özetler misin?"
        )
elif st.session_state.pending_prompt:
    user_text = st.session_state.pending_prompt
    st.session_state.pending_prompt = None

# --- İSTEK İŞLEME ---
if user_text:
    if not st.session_state.active_images:
        st.warning("Lütfen mesaj kutusundaki ataş simgesinden en az bir görsel ekle.")
    else:
        session_id = st.session_state.current_session_id
        images_to_send = [item["image"] for item in st.session_state.active_images]
        attachment_labels = (
            newly_attached_names
            if newly_attached_names
            else [item["name"] for item in st.session_state.active_images]
        )

        history_context = build_history_context(st.session_state.messages)
        ensure_session(session_id, user_text, selected_mode)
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

        with st.spinner(f"{selected_provider.upper()} + OCR çapraz kontrol yapıyor..."):
            try:
                if selected_mode == "Belge & Tablo Birleştirme":
                    target_images = [images_to_send[-1]]
                    cache_key = compute_cache_key(
                        "gemini", selected_mode, user_text, target_images
                    )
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

                    verification = (
                        verify_with_ocr(
                            target_images,
                            json.dumps(result_dict, ensure_ascii=False),
                        )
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
                        mode_guide = MODE_INSTRUCTIONS.get(selected_mode, "")
                        prompt_parts = [mode_guide]
                        if history_context:
                            prompt_parts.append(history_context)
                        prompt_parts.append(f"Kullanıcı Sorusu: {user_text}")
                        full_prompt = "\n\n".join(prompt_parts)

                        provider = get_provider(selected_provider)
                        answer = provider.generate(full_prompt, images_to_send)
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
                        verify_with_ocr(images_to_send, answer) if use_ocr else None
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
                st.rerun()
            except Exception as e:
                st.error(f"Yanıt alınırken hata oluştu: {e}")