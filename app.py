import altair as alt
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Household Electricity Predictor", page_icon="⚡", layout="wide")

# ---------- 1. Fixed values (EDA + evaluation results) ----------
AVG_ALL, AVG_NO_AC, AVG_AC = 123, 103, 248       # survey averages (units/month)
MAE = 41                                         # test data average error

# ---------- 2. English / Tamil text ----------
TEXT = {
    "English": {
        "title": "Household Electricity Predictor",
        "sub": "Enter your household details. Your monthly units and estimated bill update instantly.",
        "tab1": "Predict", "tab2": "About the model",
        "house": "House", "appl": "Appliances",
        "members": "Family members", "type": "House type", "area": "Floor area (sq.ft)",
        "fridge": "Refrigerator (always on)", "tv": "TV hours per day",
        "wash": "Washing machine hours per week", "fans": "Number of fans",
        "ac": "Number of ACs", "ac_h": "AC hours per day (each AC)",
        "expected": "Expected monthly usage", "units": "units",
        "bill": "Estimated bill", "vs": "Compared with survey average",
        "err": f"This is an estimate. The model's average error is about {MAE} units.",
        "slab": "Your tariff block", "compare": "How your house compares",
        "you": "Your house", "avg": "Survey average", "noac": "Homes without AC", "withac": "Homes with AC",
        "save": "Ways to save", "cut": "Reduce AC use by (hours per day)",
        "cut_msg": "About **{u} units** and **Rs. {r}** less per month.",
        "slab_msg": "Use **{u} units less** to reach the {t}-unit block. Your bill drops by about **Rs. {r}**.",
        "low_msg": "You are already in the lowest tariff block.",
        "types": ["Single house, one floor", "Single house, two floors",
                  "Single house, more than two floors", "Flat", "Other"],
    },
    "தமிழ்": {
        "title": "வீட்டு மின்சாரப் பாவனை கணிப்பு",
        "sub": "உங்கள் வீட்டு விவரங்களைக் கொடுங்கள். மாதாந்த அலகுகளும் கட்டண மதிப்பீடும் உடனே தெரியும்.",
        "tab1": "கணிப்பு", "tab2": "Model பற்றி",
        "house": "வீடு", "appl": "மின் சாதனங்கள்",
        "members": "குடும்ப அங்கத்தவர்கள்", "type": "வீட்டு வகை", "area": "தரைப் பரப்பு (சதுர அடி)",
        "fridge": "குளிர்சாதனப் பெட்டி (எப்போதும் இயங்கும்)", "tv": "தொலைக்காட்சி (ஒரு நாளில் மணிநேரம்)",
        "wash": "சலவை இயந்திரம் (ஒரு வாரத்தில் மணிநேரம்)", "fans": "மின்விசிறிகளின் எண்ணிக்கை",
        "ac": "AC எண்ணிக்கை", "ac_h": "ஒவ்வொரு AC-யும் ஒரு நாளில் இயங்கும் மணிநேரம்",
        "expected": "எதிர்பார்க்கப்படும் மாதப் பாவனை", "units": "அலகுகள்",
        "bill": "கட்டண மதிப்பீடு", "vs": "சராசரியுடன் ஒப்பீடு",
        "err": f"இது ஒரு மதிப்பீடு மட்டுமே. சராசரிப் பிழை சுமார் {MAE} அலகுகள்.",
        "slab": "உங்கள் கட்டணப் பிரிவு", "compare": "மற்ற வீடுகளுடன் ஒப்பீடு",
        "you": "உங்கள் வீடு", "avg": "சராசரி வீடு", "noac": "AC இல்லாத வீடுகள்", "withac": "AC உள்ள வீடுகள்",
        "save": "சேமிக்கும் வழிகள்", "cut": "AC பாவனையைக் குறைக்க (ஒரு நாளில் மணிநேரம்)",
        "cut_msg": "மாதத்துக்கு சுமார் **{u} அலகுகள்**, **ரூ. {r}** குறையும்.",
        "slab_msg": "**{u} அலகுகள்** குறைத்தால் {t} அலகுப் பிரிவுக்குள் வரலாம். கட்டணம் சுமார் **ரூ. {r}** குறையும்.",
        "low_msg": "நீங்கள் ஏற்கெனவே மிகக் குறைந்த கட்டணப் பிரிவில் உள்ளீர்கள்.",
        "types": ["தனி வீடு, ஒரு மாடி", "தனி வீடு, இரண்டு மாடி",
                  "தனி வீடு, இரண்டுக்கு மேற்பட்ட மாடி", "Flat", "வேறு"],
    },
}
# Model-ku theriyira house type names (maathaatheenga)
MODEL_TYPES = ["Single House - Single Floor", "Single House - Double Floor",
               "Single House - More than 2 floors", "Flat", "Other"]

# ---------- 3. Style ----------
st.markdown("""<style>
.block-container {max-width: 1180px; padding-top: 3.2rem;}
.head h1 {font-size: 2.3rem; line-height: 1.25; padding: 0; margin: 0;}
.head p {margin: .5rem 0 0; opacity: .75;}
.label {font-size: .95rem; opacity: .75; margin-bottom: .5rem;}
.meter {display: flex; align-items: flex-end; gap: 5px; flex-wrap: wrap;}
.meter b {background: #17211F; color: #fff; font: 600 2.7rem/1 Consolas, Menlo, monospace;
          padding: .6rem .7rem; border-radius: 5px;}
.meter b:nth-of-type(4) {background: #B3261E;}
.meter span {margin-left: .5rem; font-size: 1.1rem;}
.slabs {display: flex; gap: 4px; margin: .2rem 0 1rem;}
.slabs div {flex: 1; text-align: center; font-size: .82rem; padding: .4rem 0;
            border-radius: 4px; background: rgba(11,93,91,.10); white-space: nowrap;}
.slabs .on {background: #0B5D5B; color: #fff; font-weight: 600;}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def load_model():                                # model-a oru thadava mattum load
    return joblib.load("model.pkl")


def monthly_bill(units):
    """PUCSL domestic tariff (11 May 2026 muthal) + 2.5% SSCL, 30-day bill."""
    u = round(units)
    if u <= 0:
        return 0
    if u <= 60:
        energy = min(u, 30) * 5 + max(u - 30, 0) * 9
        fixed = 80 if u <= 30 else 210
    elif u <= 180:
        energy = (60 * 14 + min(u - 60, 30) * 20 + min(max(u - 90, 0), 30) * 28
                  + max(u - 120, 0) * 44)
        fixed = 400 if u <= 90 else 1000 if u <= 120 else 1500
    else:
        energy = 180 * 32.5 + (u - 180) * 100
        fixed = 2500
    return (energy + fixed) * 1.025


# ---------- 4. Header ----------
h1, h2 = st.columns([4, 1])
lang = h2.radio("Language", list(TEXT), horizontal=True, label_visibility="collapsed")
t = TEXT[lang]
h1.markdown(f"<div class='head'><h1>⚡ {t['title']}</h1><p>{t['sub']}</p></div>",
            unsafe_allow_html=True)
tab1, tab2 = st.tabs([t["tab1"], t["tab2"]])

# ---------- 5. Predict page ----------
with tab1:
    left, right = st.columns([1, 1], gap="large")

    with left:
        with st.container(border=True):
            st.subheader(t["house"])
            a, b = st.columns(2)
            members = a.number_input(t["members"], 1, 13, 4, key="members")
            area = b.number_input(t["area"], 100, 9000, 1000, step=50, key="area")
            kind = st.selectbox(t["type"], range(5), index=st.session_state.get("kind", 0),
                                format_func=lambda i: t["types"][i], key=f"kind_{lang}")
            st.session_state["kind"] = kind      # language maathinaalum select pannathu irukkum
            fridge = st.checkbox(t["fridge"], value=True, key="fridge")
        with st.container(border=True):
            st.subheader(t["appl"])
            fans = st.slider(t["fans"], 0, 15, 3, key="fans")
            tv = st.slider(t["tv"], 0, 24, 4, key="tv")
            wash = st.slider(t["wash"], 0, 40, 2, key="wash")
            ac = st.slider(t["ac"], 0, 8, 0, key="ac")
            ac_h = st.slider(t["ac_h"], 0, 24, 6, key="ac_h") if ac > 0 else 0

    def predict(hours):                          # model-ku weekly hours thevai, so x 7
        row = pd.DataFrame([{
            "no_of_household_members": members, "type_of_house": MODEL_TYPES[kind],
            "floor_area": area, "Refrigerator": 168 if fridge else 0,
            "TV": tv * 7, "Washing Machine": wash, "fans": fans,
            "ac_count": ac, "ac_hours": ac * hours * 7}])
        return max(0, round(load_model().predict(row)[0]))

    units = predict(ac_h)
    bill = monthly_bill(units)

    with right:
        with st.container(border=True):
            digits = "".join(f"<b>{d}</b>" for d in f"{units:04d}")
            st.markdown(f"<div class='label'>{t['expected']}</div>"
                        f"<div class='meter'>{digits}<span>{units} {t['units']}</span></div>",
                        unsafe_allow_html=True)
            st.write("")
            a, b = st.columns(2)
            a.metric(t["bill"], f"Rs. {bill:,.0f}")
            b.metric(t["vs"], f"{units - AVG_ALL:+d}")
            blocks = [(30, "0–30"), (60, "31–60"), (90, "61–90"),
                      (120, "91–120"), (180, "121–180"), (10**9, "180+")]
            now = next(i for i, (top, _) in enumerate(blocks) if units <= top)
            st.markdown(f"<div class='label'>{t['slab']}</div><div class='slabs'>" + "".join(
                f"<div class='{'on' if i == now else ''}'>{name}</div>"
                for i, (_, name) in enumerate(blocks)) + "</div>", unsafe_allow_html=True)
            st.caption(t["err"])

        with st.container(border=True):
            st.subheader(t["compare"])
            data = pd.DataFrame({"home": [t["you"], t["avg"], t["noac"], t["withac"]],
                                 "units": [units, AVG_ALL, AVG_NO_AC, AVG_AC],
                                 "mine": [True, False, False, False]})
            base = alt.Chart(data).encode(
                y=alt.Y("home:N", sort=None, title=None, axis=alt.Axis(labelLimit=200)),
                x=alt.X("units:Q", title=None, axis=None,
                        scale=alt.Scale(domain=[0, max(units, AVG_AC) * 1.15])))
            bars = base.mark_bar(cornerRadiusEnd=3, height=22).encode(
                color=alt.condition("datum.mine", alt.value("#0B5D5B"), alt.value("#A9BDBA")))
            nums = base.mark_text(align="left", dx=6, fontSize=13).encode(text="units:Q")
            st.altair_chart((bars + nums).properties(height=170))

        with st.container(border=True):
            st.subheader(t["save"])
            if ac > 0 and ac_h > 0:
                cut = st.slider(t["cut"], 1, max(ac_h, 2), 1, key="cut")
                less = predict(max(ac_h - cut, 0))
                if less < units:
                    st.markdown(t["cut_msg"].format(u=units - less, r=f"{bill - monthly_bill(less):,.0f}"))
            if now == 0:
                st.markdown(t["low_msg"])
            else:
                top = blocks[now - 1][0]
                st.markdown(t["slab_msg"].format(u=units - top, t=top, r=f"{bill - monthly_bill(top):,.0f}"))

# ---------- 6. About page ----------
with tab2:
    a, b = st.columns(2, gap="large")
    with a:
        st.subheader("Test results")
        m1, m2, m3 = st.columns(3)
        m1.metric("MAE", "41.4")
        m2.metric("RMSE", "66.5")
        m3.metric("R²", "0.365")
        st.write("Always guessing the average gives an MAE of 59.1, so the model reduces the error by about 30%.")
        st.subheader("Model selection (5-fold cross validation)")
        st.table(pd.DataFrame({"Model": ["Linear Regression (selected)", "Random Forest", "Decision Tree"],
                               "MAE": ["43.9", "45.0", "48.0"],
                               "R²": ["0.438", "0.429", "0.296"]}).set_index("Model"))
    with b:
        st.subheader("Dataset")
        st.write("RECON-SL by LIRNEasia: real electricity records and survey answers from Sri Lankan "
                 "homes. 4,048 homes were collected and 3,946 were used after cleaning.")
        st.subheader("Limits")
        st.markdown("- Homes are from the LECO supply area only, not all of Sri Lanka.\n"
                    "- High-usage homes are predicted less accurately.\n"
                    "- Savings are model estimates, not guaranteed results.\n"
                    "- Bill uses the PUCSL domestic tariff effective 11 May 2026 plus 2.5% SSCL, for a 30-day month.")

st.divider()
st.caption("A.U.M. Ahsan · 2020/ICTS/24 · Machine Learning Project (ICAE 03)")
