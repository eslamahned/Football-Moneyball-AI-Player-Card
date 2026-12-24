import streamlit as st
import pandas as pd
import numpy as np
import joblib
import html
import streamlit.components.v1 as components

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Football Moneyball",
    page_icon="⚽",
    layout="wide"
)

# ==========================================
# LOAD MODELS
# ==========================================

@st.cache_resource
def load_artifacts():
    return joblib.load("football_moneyball.pkl")


artifacts = load_artifacts()

reg_model = artifacts['regression_model']
cls_model = artifacts['classification_model']

scaler = artifacts['scaler']
ohe_encoder = artifacts['ohe_encoder']
binary_encoder = artifacts['binary_encoder']

feature_columns = artifacts['feature_columns']


# ==========================================
# MAIN DESIGN
# ==========================================

st.markdown("""
<style>

.stApp {
    background: radial-gradient(circle at top, #30302a, #101010 70%);
    color: white;
}

.main-title {
    text-align: center;
    font-size: 46px;
    font-weight: 1000;
    letter-spacing: 3px;
    color: #E8C66A;
    margin-top: 20px;
}

.subtitle {
    text-align: center;
    color: #BBBBBB;
    font-size: 14px;
    letter-spacing: 4px;
    margin-bottom: 35px;
}

.section-title {
    color: #E8C66A;
    font-size: 25px;
    font-weight: 900;
    margin-bottom: 20px;
}

[data-testid="stForm"] {
    background: #1D1D1D;
    padding: 25px;
    border: 1px solid #B8953E;
    border-radius: 18px;
}

label {
    color: #E5D6A3 !important;
    font-weight: 600 !important;
}

.stButton button {
    background: linear-gradient(90deg, #B8953E, #F5D77A);
    color: black;
    font-weight: 900;
    border: none;
    border-radius: 12px;
    height: 52px;
    font-size: 17px;
}

.stButton button:hover {
    background: linear-gradient(90deg, #F5D77A, #B8953E);
    color: black;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="main-title">FOOTBALL MONEYBALL</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI PLAYER RATING & POSITION PREDICTOR</div>',
    unsafe_allow_html=True
)

st.markdown("---")


# ==========================================
# PLAYER INPUT
# ==========================================

st.markdown(
    '<div class="section-title">⚽ CREATE YOUR PLAYER</div>',
    unsafe_allow_html=True
)

with st.form("player_form"):

    col1, col2 = st.columns(2)

    with col1:

        player_name = st.text_input(
            "Player Name",
            value="Eslam Ahmed"
        )

        club_name = st.text_input(
            "Club Name",
            value="Real Madrid"
        )

        age = st.number_input(
            "Age", 16, 45, 22
        )

        height_cm = st.number_input(
            "Height (cm)", 150, 220, 180
        )

        preferred_foot = st.selectbox(
            "Preferred Foot",
            ["Right", "Left"]
        )

    with col2:

        pace = st.slider("Pace", 0, 100, 75)
        shooting = st.slider("Shooting", 0, 100, 70)
        passing = st.slider("Passing", 0, 100, 75)
        dribbling = st.slider("Dribbling", 0, 100, 78)
        defending = st.slider("Defending", 0, 100, 50)
        physic = st.slider("Physical", 0, 100, 70)

        attacking_finishing = st.slider(
            "Attacking Finishing", 0, 100, 70
        )

        power_stamina = st.slider(
            "Power Stamina", 0, 100, 75
        )

    submitted = st.form_submit_button(
        "⚡ GENERATE PLAYER CARD",
        use_container_width=True
    )


# ==========================================
# PREDICTION
# ==========================================

if submitted:

    if not player_name.strip() or not club_name.strip():

        st.error("Please enter player name and club name.")

    else:

        try:

            input_data = pd.DataFrame([{
                'age': age,
                'height_cm': height_cm,
                'pace': pace,
                'shooting': shooting,
                'passing': passing,
                'dribbling': dribbling,
                'defending': defending,
                'physic': physic,
                'attacking_finishing': attacking_finishing,
                'power_stamina': power_stamina,
                'preferred_foot': preferred_foot,
                'club_name': club_name
            }])

            # One-Hot Encoding

            foot_encoded = ohe_encoder.transform(
                input_data[['preferred_foot']]
            )

            foot_df = pd.DataFrame.sparse.from_spmatrix(
                foot_encoded,
                columns=ohe_encoder.get_feature_names_out(
                    ['preferred_foot']
                ),
                index=input_data.index
            )

            # Binary Encoding

            club_df = binary_encoder.transform(
                input_data[['club_name']]
            )

            # Combine Features

            numerical_df = input_data.drop(
                columns=['preferred_foot', 'club_name']
            )

            X_input = pd.concat(
                [numerical_df, foot_df, club_df],
                axis=1
            )

            X_input = X_input.reindex(
                columns=feature_columns,
                fill_value=0
            )

            # Scaling

            X_scaled = scaler.transform(X_input)

            # ANN Predictions

            predicted_position = cls_model.predict(
                X_scaled
            )[0]

            predicted_overall = reg_model.predict(
                X_scaled
            )[0]

            predicted_overall = int(
                np.clip(round(predicted_overall), 0, 99)
            )

            # ==================================
            # FIFA PLAYER CARD
            # ==================================

            safe_name = html.escape(player_name)
            safe_club = html.escape(club_name)
            safe_position = html.escape(str(predicted_position))

            card_html = f"""
            <!DOCTYPE html>
            <html>
            <head>

            <style>

                * {{
                    box-sizing: border-box;
                }}

                body {{
                    margin: 0;
                    padding: 10px;
                    background: transparent;
                    font-family: Arial, sans-serif;
                }}

                .fifa-card {{
                    width: 340px;
                    min-height: 510px;
                    margin: 10px auto;
                    padding: 25px 22px;
                    border-radius: 25px;

                    background:
                        linear-gradient(
                            145deg,
                            #fff0b5,
                            #d9b75e,
                            #a77c28,
                            #f5df9a,
                            #b58b35
                        );

                    border: 4px solid #f8e9b5;

                    box-shadow:
                        0 0 20px rgba(232,198,106,0.4),
                        0 15px 40px rgba(0,0,0,0.5);

                    color: #241b0b;
                    text-align: center;
                    position: relative;
                }}

                .card-top {{
                    display: flex;
                    justify-content: space-between;
                    align-items: flex-start;
                }}

                .card-rating {{
                    font-size: 65px;
                    font-weight: 1000;
                    line-height: 1;
                }}

                .card-position {{
                    font-size: 23px;
                    font-weight: 900;
                    margin-top: 5px;
                }}

                .card-badge {{
                    font-size: 12px;
                    font-weight: 900;
                    letter-spacing: 2px;
                    margin-top: 10px;
                }}

                .card-avatar {{
                    font-size: 105px;
                    margin: 20px auto 10px;
                    line-height: 1.2;
                    text-shadow: 0 5px 5px rgba(0,0,0,0.3);
                }}

                .card-name {{
                    font-size: 25px;
                    font-weight: 1000;
                    text-transform: uppercase;
                    padding: 12px 0;
                    border-top: 2px solid rgba(80,55,10,0.5);
                    border-bottom: 2px solid rgba(80,55,10,0.5);
                }}

                .card-club {{
                    font-size: 15px;
                    font-weight: 800;
                    margin-top: 10px;
                }}

                .card-stats {{
                    display: grid;
                    grid-template-columns: 1fr 1fr;
                    gap: 14px;
                    margin: 22px 10px;
                    text-align: left;
                }}

                .stat-item {{
                    display: flex;
                    justify-content: space-between;
                    font-size: 17px;
                    font-weight: 900;
                    border-bottom: 1px solid rgba(80,55,10,0.3);
                    padding-bottom: 5px;
                }}

                .stat-label {{
                    font-weight: 600;
                }}

                .card-footer {{
                    font-size: 11px;
                    font-weight: 1000;
                    letter-spacing: 4px;
                    margin-top: 20px;
                }}

            </style>

            </head>

            <body>

                <div class="fifa-card">

                    <div class="card-top">

                        <div>
                            <div class="card-rating">
                                {predicted_overall}
                            </div>

                            <div class="card-position">
                                {safe_position}
                            </div>

                            <div class="card-badge">
                                GOLD
                            </div>
                        </div>

                        <div style="font-size:35px;">
                            🏆
                        </div>

                    </div>

                    <div class="card-avatar">
                        ⚽
                    </div>

                    <div class="card-name">
                        {safe_name}
                    </div>

                    <div class="card-club">
                        {safe_club}
                    </div>

                    <div class="card-stats">

                        <div class="stat-item">
                            <span class="stat-label">PAC</span>
                            <span>{pace}</span>
                        </div>

                        <div class="stat-item">
                            <span class="stat-label">SHO</span>
                            <span>{shooting}</span>
                        </div>

                        <div class="stat-item">
                            <span class="stat-label">PAS</span>
                            <span>{passing}</span>
                        </div>

                        <div class="stat-item">
                            <span class="stat-label">DRI</span>
                            <span>{dribbling}</span>
                        </div>

                        <div class="stat-item">
                            <span class="stat-label">DEF</span>
                            <span>{defending}</span>
                        </div>

                        <div class="stat-item">
                            <span class="stat-label">PHY</span>
                            <span>{physic}</span>
                        </div>

                    </div>

                    <div class="card-footer">
                        FOOTBALL MONEYBALL
                    </div>

                </div>

            </body>
            </html>
            """

            st.markdown("---")

            st.markdown(
                '<div class="section-title">🏆 YOUR AI PLAYER CARD</div>',
                unsafe_allow_html=True
            )

            components.html(
                card_html,
                height=560,
                scrolling=False
            )

            st.success("Player card generated successfully!")

            st.caption(
                "Overall Rating and Position are predicted using trained ANN models."
            )

        except Exception as e:

            st.error(f"Prediction Error: {e}")
