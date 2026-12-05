import json
import os
import tempfile
from datetime import datetime
import pandas as pd
import streamlit as st
from src.config import DEFAULT_PROVIDER
from src.image_utils import validate_and_prepare_image
from src.providers import get_provider
from src.extractor import extract_structured_data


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
    /* Sol menü başlık kartı */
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
    /* Üst durum şeridi */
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
    /* Dosya çipleri */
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
    /* Yeşil doğrulama şeridi */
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
    /* Sohbet mesaj kartları */
    [data-testid="stChatMessage"] {
        background: #FFFFFF;
        border: 1px solid #ECEEF5;
        border-radius: 14px;
        padding: 14px 18px;
        margin-bottom: 12px;
        box-shadow: 0 1px 2px rgba(16, 24, 40, 0.03);
    }
    /* Sol menü alt durum kutusu */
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
    """Mevcut sohbeti oturum içi geçmişe alır ve temiz bir sohbet başlatır."""
    if st.session_state.messages:
        first_user = next(
            (m["content"] for m in st.session_state.messages if m["role"] == "user"),
            "Adsız Sohbet",
        )
        title = (first_user[:28] + "...") if len(first_user) > 28 else first_user
        st.session_state.saved_chats.insert(
            0,
            {
                "title": title,
                "messages": list(st.session_state.messages),
            },
        )
    st.session_state.messages = []
    st.session_state.active_images = []


# --- SESSION STATE ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "active_images" not in st.session_state:
    st.session_state.active_images = []
if "saved_chats" not in st.session_state:
    st.session_state.saved_chats = []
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

    st.markdown('<div class="sidebar-label">Son Sohbetler</div>', unsafe_allow_html=True)
    if not st.session_state.saved_chats:
        st.caption("Henüz kaydedilmiş sohbet yok.")
    else:
        for i, chat in enumerate(st.session_state.saved_chats[:6]):
            if st.button(f"💬 {chat['title']}", key=f"hist_{i}", use_container_width=True):
                st.session_state.messages = list(chat["messages"])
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

    st.markdown(
        f"""
        <div class="status-footer">
            <span class="dot-green">●</span> {selected_provider.upper()} • Kanıt Koruması Aktif
        </div>
        """,
        unsafe_allow_html=True,
    )

# --- ÜST BİLGİ ŞERİDİ ---
st.markdown(
    f"""
    <div class="top-bar">
        <span class="pill-verify">🛡️ Kaynak Doğrulama Aktif</span>
        <span class="pill-session">● Çevrimiçi Analiz Oturumu • {selected_provider.upper()} Aktif</span>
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

            st.markdown(
                f'<div class="verify-banner">✅ Doğrulama Notu: {data.get("guven_notu", "Görsel kanıtlara göre çıkarıldı.")}</div>',
                unsafe_allow_html=True,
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
                st.markdown(
                    f'<div class="verify-banner">✅ Görsel ve Metin Kanıt Koruması Aktif • {msg.get("provider", "").upper()} ({msg.get("timestamp", "")})</div>',
                    unsafe_allow_html=True,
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

# --- MESAJ KUTUSU (KUTU İÇİ DOSYA EKLEME) ---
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
        images_to_send = [item["image"] for item in st.session_state.active_images]
        attachment_labels = (
            newly_attached_names
            if newly_attached_names
            else [item["name"] for item in st.session_state.active_images]
        )

        st.session_state.messages.append(
            {
                "role": "user",
                "content": user_text,
                "attachments": attachment_labels,
            }
        )

        now_str = datetime.now().strftime("%H:%M")

        with st.spinner(f"{selected_provider.upper()} analiz ediyor..."):
            try:
                if selected_mode == "Belge & Tablo Birleştirme":
                    result = extract_structured_data(images_to_send[-1], user_text)
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": result.ozet,
                            "extraction": result.model_dump(),
                            "provider": selected_provider,
                            "timestamp": now_str,
                        }
                    )
                else:
                    mode_guide = MODE_INSTRUCTIONS.get(selected_mode, "")
                    full_prompt = f"{mode_guide}\n\nKullanıcı Sorusu: {user_text}"
                    provider = get_provider(selected_provider)
                    answer = provider.generate(full_prompt, images_to_send)
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "provider": selected_provider,
                            "timestamp": now_str,
                        }
                    )
                st.rerun()
            except Exception as e:
                st.error(f"Yanıt alınırken hata oluştu: {e}")