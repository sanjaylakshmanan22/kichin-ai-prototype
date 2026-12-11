
import streamlit as st
import pandas as pd

from config import SARVAM_API_KEY
from data_loader import load_restaurants, search_restaurants
from ai_assistant import get_ai_response
from voice_service import transcribe_audio, generate_voice


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="KICHIN AI",
    page_icon="🍽️",
    layout="centered",
    initial_sidebar_state="collapsed"
)


# =========================================================
# VALIDATE API KEY
# =========================================================

if not SARVAM_API_KEY:
    st.error("SARVAM_API_KEY is missing. Check your .env file.")
    st.stop()


# =========================================================
# LOAD DATASET
# =========================================================

@st.cache_data
def get_dataset():
    return load_restaurants()


try:
    restaurants, dataset_info = get_dataset()

except Exception as error:
    st.error(f"Dataset loading failed: {error}")
    st.info(
        "Check that your extracted CSV files are inside "
        "the data/swiggy folder."
    )
    st.stop()


# =========================================================
# SESSION STATE
# =========================================================

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hi! 👋 Welcome to KICHIN!\n\n"
                "I'm your personal food discovery assistant. "
                "I can help you find restaurants, explore cuisines "
                "and compare ratings.\n\n"
                "Which city or cuisine are you interested in?"
            )
        }
    ]

if "last_audio" not in st.session_state:
    st.session_state.last_audio = None

if "voice_enabled" not in st.session_state:
    st.session_state.voice_enabled = True

if "favorites" not in st.session_state:
    st.session_state.favorites = []


# =========================================================
# MOBILE RESPONSIVE DESIGN
# =========================================================

st.markdown("""
<style>

.stApp {
    background: #F8F7FC;
}

.block-container {
    max-width: 850px;
    padding-top: 1rem;
    padding-bottom: 2rem;
}

#MainMenu, footer, header {
    visibility: hidden;
}

.kichin-header {
    background: linear-gradient(135deg, #7138C8, #A66BE8);
    color: white;
    padding: 18px;
    border-radius: 16px;
    margin-bottom: 14px;
}

.kichin-header h2 {
    color: white;
    margin: 0;
    font-size: 25px;
}

.kichin-header p {
    color: #F0E5FF;
    margin: 5px 0 0;
    font-size: 13px;
}

.stat-card {
    background: white;
    padding: 13px;
    border-radius: 12px;
    border: 1px solid #ECE7F5;
    text-align: center;
}

.stat-number {
    font-size: 20px;
    font-weight: 800;
    color: #7138C8;
}

.stat-label {
    color: #888398;
    font-size: 11px;
}

.restaurant-card {
    background: white;
    padding: 14px;
    border: 1px solid #ECE7F5;
    border-radius: 13px;
    margin-bottom: 9px;
}

.restaurant-name {
    font-size: 16px;
    font-weight: 750;
    color: #29233B;
}

.restaurant-details {
    font-size: 12px;
    color: #827C90;
    margin-top: 5px;
}

.restaurant-rating {
    color: #16834C;
    font-weight: 700;
    font-size: 13px;
}

.stButton > button {
    min-height: 44px;
    border-radius: 11px;
    font-weight: 600;
}

.stButton > button[kind="primary"] {
    background: #7138C8;
    color: white;
    border: none;
}

[data-testid="stChatMessage"] {
    border-radius: 15px;
    padding: 10px;
    margin-bottom: 9px;
}

[data-testid="stExpander"] {
    background: white;
    border: 1px solid #ECE7F5;
    border-radius: 13px;
    margin-bottom: 10px;
}

.kichin-footer {
    text-align: center;
    color: #9993A7;
    font-size: 11px;
    padding: 18px 0;
}

@media screen and (max-width: 768px) {
    .block-container {
        padding: 0.6rem 0.65rem 1rem;
    }

    .kichin-header {
        padding: 14px;
        border-radius: 13px;
    }

    .kichin-header h2 {
        font-size: 22px;
    }

    .stButton > button {
        min-height: 47px;
    }

    [data-testid="stChatMessage"] {
        padding: 9px;
    }

    [data-testid="stChatInput"] textarea {
        font-size: 16px !important;
    }
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# HEADER
# =========================================================

st.markdown("""
<div class="kichin-header">
    <h2>🍽️ KICHIN</h2>
    <p>● Your personal AI food discovery assistant</p>
</div>
""", unsafe_allow_html=True)


# =========================================================
# DATASET INFORMATION
# =========================================================

col1, col2 = st.columns(2)

with col1:
    st.markdown(
        f"""
        <div class="stat-card">
            <div class="stat-number">{len(restaurants):,}</div>
            <div class="stat-label">Restaurants loaded</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col2:
    city_count = restaurants["city"].replace("", pd.NA).nunique()

    st.markdown(
        f"""
        <div class="stat-card">
            <div class="stat-number">{city_count:,}</div>
            <div class="stat-label">Locations available</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# RESTAURANT DISCOVERY
# =========================================================

st.markdown("### 🔎 Discover Restaurants")

available_cities = sorted([
    city for city in restaurants["city"].unique()
    if city and city.lower() != "nan"
])

available_cuisines = sorted(set(
    cuisine.strip()
    for value in restaurants["cuisine"].dropna()
    for cuisine in str(value).split(",")
    if cuisine.strip()
))

with st.expander("Filter restaurants", expanded=False):

    selected_city = st.selectbox(
        "Select city",
        ["All"] + available_cities,
        key="city_filter"
    )

    selected_cuisine = st.selectbox(
        "Select cuisine",
        ["All"] + available_cuisines,
        key="cuisine_filter"
    )

    minimum_rating = st.slider(
        "Minimum rating",
        min_value=0.0,
        max_value=5.0,
        value=0.0,
        step=0.5
    )

    max_cost = st.number_input(
        "Maximum approximate cost for two (₹)",
        min_value=0,
        max_value=100000,
        value=0,
        step=100,
        help="Set 0 to ignore the cost filter."
    )

discovery_query = st.text_input(
    "Search restaurants",
    placeholder="Try biryani, pizza, Chennai..."
)

filtered_restaurants = search_restaurants(
    restaurants,
    query=discovery_query,
    city=selected_city,
    cuisine=selected_cuisine,
    min_rating=minimum_rating,
    max_cost=max_cost if max_cost > 0 else None,
    limit=50
)

st.caption(
    f"{len(filtered_restaurants)} matching restaurants"
)

if filtered_restaurants.empty:

    st.info(
        "No restaurants match these filters. "
        "Try changing your search."
    )

else:

    for index, (_, restaurant) in enumerate(
        filtered_restaurants.iterrows()
    ):

        name = restaurant["name"]
        city = restaurant["city"]
        cuisine = restaurant["cuisine"]
        rating = restaurant["rating"]
        cost = restaurant["cost"]
        address = restaurant["address"]

        rating_text = (
            f"⭐ {rating:.1f}/5"
            if pd.notna(rating)
            else "Rating unavailable"
        )

        cost_text = (
            f"₹{cost:,.0f} approximate cost"
            if pd.notna(cost)
            else "Cost unavailable"
        )

        st.markdown(
            f"""
            <div class="restaurant-card">
                <div class="restaurant-name">{name}</div>
                <div class="restaurant-details">
                    📍 {city or "Location unavailable"}
                    <br>
                    🍴 {cuisine or "Cuisine unavailable"}
                    <br>
                    <span class="restaurant-rating">
                        {rating_text}
                    </span>
                    <br>
                    {cost_text}
                    <br>
                    {address}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        favorite_key = f"{name}|{city}|{address}"

        if favorite_key in st.session_state.favorites:
            button_label = "♥ Saved"
        else:
            button_label = "♡ Save restaurant"

        if st.button(
            button_label,
            key=f"favorite_{index}",
            use_container_width=True
        ):

            if favorite_key in st.session_state.favorites:
                st.session_state.favorites.remove(favorite_key)
            else:
                st.session_state.favorites.append(favorite_key)

            st.rerun()


# =========================================================
# FAVORITES
# =========================================================

with st.expander(
    f"❤️ Saved Restaurants ({len(st.session_state.favorites)})"
):

    if not st.session_state.favorites:
        st.caption("You haven't saved any restaurants yet.")
    else:
        for favorite in st.session_state.favorites:
            st.write("♥ " + favorite.split("|")[0])


# =========================================================
# VOICE SETTING
# =========================================================

with st.expander("⚙️ Assistant Settings"):

    st.session_state.voice_enabled = st.toggle(
        "Enable spoken AI responses",
        value=st.session_state.voice_enabled
    )

    st.caption(
        "Voice: Sarvam Bulbul V4 Flash · shubh_enhi_ads"
    )


# =========================================================
# CHAT SECTION
# =========================================================

st.markdown("### 💬 Chat with KICHIN")

for index, message in enumerate(st.session_state.messages):

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if (
            message["role"] == "assistant"
            and index == len(st.session_state.messages) - 1
            and st.session_state.last_audio is not None
        ):
            st.audio(
                st.session_state.last_audio,
                format="audio/wav"
            )


# =========================================================
# MESSAGE PROCESSING
# =========================================================

def process_message(user_message):

    user_message = user_message.strip()

    if not user_message:
        return

    # Save user message.
    st.session_state.messages.append({
        "role": "user",
        "content": user_message
    })

    # Pass earlier messages as conversation history.
    conversation = st.session_state.messages[:-1]

    try:

        with st.spinner("KICHIN is thinking..."):

            answer = get_ai_response(
                restaurants,
                conversation,
                user_message
            )

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })

        st.session_state.last_audio = None

        if st.session_state.voice_enabled:

            try:
                with st.spinner("Preparing voice response..."):
                    st.session_state.last_audio = generate_voice(answer)

            except Exception:
                st.session_state.last_audio = None

    except Exception as error:

        st.session_state.messages.append({
            "role": "assistant",
            "content": (
                "Sorry! I couldn't connect to the AI service. "
                "Please try again."
            )
        })

        st.error(f"AI service error: {error}")


# =========================================================
# TEXT CHAT INPUT
# =========================================================

user_input = st.chat_input(
    "Ask KICHIN about restaurants or food..."
)

if user_input:
    process_message(user_input)
    st.rerun()


# =========================================================
# VOICE INPUT
# =========================================================

with st.expander("🎙️ Talk to KICHIN", expanded=False):

    st.write("Record your question using your microphone.")

    audio_file = st.audio_input(
        "Record your voice",
        key="voice_recorder"
    )

    if st.button(
        "Send voice message",
        type="primary",
        use_container_width=True,
        disabled=audio_file is None
    ):

        try:

            with st.spinner("Understanding your voice..."):

                transcript = transcribe_audio(audio_file)

            if transcript and transcript.strip():

                st.caption(f"You said: {transcript}")

                process_message(transcript)

                st.rerun()

            else:
                st.warning("No speech detected.")

        except Exception as error:

            st.error(f"Voice recognition error: {error}")


# =========================================================
# DATASET DETAILS
# =========================================================

with st.expander("📊 Dataset information"):

    st.write(
        "Loaded CSV:",
        dataset_info["source_file"]
    )

    st.write(
        "Original rows:",
        dataset_info["source_rows"]
    )

    st.write(
        "Restaurants after cleaning:",
        dataset_info["restaurant_count"]
    )

    st.write("Detected columns:")

    st.json(dataset_info["detected_columns"])


# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div class="kichin-footer">
    Powered by KICHIN AI · Sarvam AI
    <br>
    Restaurant data from the downloaded Swiggy dataset
    <br>
    Prototype demonstration only
</div>
""", unsafe_allow_html=True)
