"""Productivity AI: Streamlit app around an existing Random Forest model."""
# 1. Imports and configuration
import io, json, uuid
from datetime import datetime
from pathlib import Path
import joblib, pandas as pd, qrcode, streamlit as st
from supabase import create_client
import plotly.graph_objects as go
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table
from reportlab.graphics.shapes import Drawing, Rect, String

BASE = Path(__file__).parent
TEAL, NAVY, INK, VERSION = "#0D9488", "#102A2A", "#172B2A", "2.3"
PAGES = {"Dashboard": "dashboard", "Productivity Assessment": "assignment", "My Results": "insights",
         "Analytics": "bar_chart", "About the Project": "info", "Share": "qr_code_2"}
STEPS = {
    "Personal information": ["age", "gender", "job_type"],
    "Digital habits": ["daily_social_media_time", "number_of_notifications", "social_platform_preference",
                       "screen_time_before_sleep"],
    "Work and productivity": ["work_hours_per_day", "breaks_during_work", "job_satisfaction_score",
                              "perceived_productivity_score"],
    "Lifestyle and wellbeing": ["sleep_hours", "stress_level", "coffee_consumption_per_day",
                                "days_feeling_burnout_per_month", "weekly_offline_hours", "uses_focus_apps",
                                "has_digital_wellbeing_enabled"],
}
DISCLAIMER = ("Educational estimate, not a medical or psychological diagnosis. The model's test results "
              "(MAE 0.71, RMSE 0.89, R² 0.752) do not guarantee accuracy for any individual.")
# feature: (section, label, whole number, help)
NUMERIC = {
    "age": ("About you", "Age", True, ""),
    "daily_social_media_time": ("Digital behaviour", "Social media (hours/day)", False, ""),
    "number_of_notifications": ("Digital behaviour", "Notifications per day", True, ""),
    "screen_time_before_sleep": ("Digital behaviour", "Screen time before sleep (hours)", False, ""),
    "work_hours_per_day": ("Work habits", "Work or study hours per day", False, ""),
    "breaks_during_work": ("Work habits", "Breaks during work", True, ""),
    "job_satisfaction_score": ("Work habits", "Job satisfaction", False, "Higher means more satisfied"),
    "perceived_productivity_score": ("Work habits", "How productive do you feel?", False,
                                     "Your own rating. The model uses it as one input."),
    "sleep_hours": ("Lifestyle", "Sleep (hours/night)", False, ""),
    "stress_level": ("Lifestyle", "Stress level", False, "Higher means more stress"),
    "coffee_consumption_per_day": ("Lifestyle", "Cups of coffee per day", True, ""),
    "days_feeling_burnout_per_month": ("Lifestyle", "Burnout days per month", True, ""),
    "weekly_offline_hours": ("Lifestyle", "Offline hours per week", False, ""),
}
CHOICES = {
    "gender": ("About you", "Gender", ["Female", "Male", "Other"]),
    "job_type": ("About you", "Job type", ["Education", "Finance", "Health", "IT", "Student", "Unemployed", "Unknown"]),
    "social_platform_preference": ("Digital behaviour", "Preferred platform",
                                   ["Facebook", "Instagram", "Telegram", "TikTok", "Twitter", "Unknown"]),
}
FLAGS = {"uses_focus_apps": ("Work habits", "I use focus apps"),
         "has_digital_wellbeing_enabled": ("Digital behaviour", "Digital wellbeing is enabled")}
LABELS = {**{k: v[1] for k, v in NUMERIC.items()}, **{k: v[1] for k, v in CHOICES.items()},
          **{k: v[1] for k, v in FLAGS.items()}}

# 2. Page setup and CSS
st.set_page_config(page_title="Productivity AI", page_icon="⚡", layout="wide")
st.markdown("""<style>
.block-container{max-width:1080px;padding-top:3.5rem}
.hero{background:#102A2A;padding:clamp(1.5rem,5vw,3.5rem);border-radius:22px;border-bottom:6px solid #0D9488;margin-bottom:1rem}
.hero h1{color:#fff;font-size:clamp(2rem,4.5vw,3.2rem);line-height:1.15;max-width:18ch}
.hero p{color:#CCFBF1;max-width:55ch;font-size:1.1rem}
.card{background:#fff;border:1px solid #dbe7e4;border-radius:14px;padding:1.1rem;margin-bottom:.8rem;min-height:130px;color:#64748B}
.card b{color:#172B2A;display:block;margin-bottom:.4rem;font-size:1.05rem}
.badge{display:inline-block;padding:.35rem 1rem;border-radius:99px;background:#CCFBF1;color:#172B2A;font-weight:700}
.stButton button,.stDownloadButton button,.stLinkButton a{border-radius:10px;min-height:2.7rem}
[data-testid="stMetric"]{background:#fff;border:1px solid #dbe7e4;border-radius:14px;padding:.8rem}
</style>""", unsafe_allow_html=True)

# 3. Model loading
@st.cache_resource(show_spinner="Loading model…")
def load_assets():
    path = next((BASE / n for n in ("productivity_model.pkl", "productivity_model.joblib", "productivity_model_1.pkl")
                 if (BASE / n).exists()), None)
    if path is None:
        raise FileNotFoundError("Model file not found next to app.py")
    model, cols = joblib.load(path), list(joblib.load(BASE / "model_columns.pkl"))
    if list(model.feature_names_in_) != cols:
        raise ValueError("model_columns.pkl does not match the model")
    model.n_jobs = 1
    return model, cols, json.loads((BASE / "stats.json").read_text())

# 4. Supabase connection and consent-based storage
@st.cache_resource(show_spinner=False)
def get_supabase_client():
    """Create a Supabase client only when credentials are configured."""
    try:
        cfg = st.secrets.get("supabase", {})
        url, key = cfg.get("url", ""), cfg.get("key", "")
    except Exception:
        return None
    if not url or not key:
        return None
    return create_client(url, key)

def save_submission(answers, predicted_score):
    """Save a consented assessment and return a private receipt token."""
    client = get_supabase_client()
    if client is None:
        return False, "Supabase credentials are not configured in Streamlit secrets."

    payload = {k: (bool(answers[k]) if k in FLAGS else answers[k])
               for k in [*NUMERIC, *CHOICES, *FLAGS]}
    receipt = str(uuid.uuid4())
    payload.update({
        "predicted_productivity_score": float(predicted_score),
        "consent_to_save": True,
        "submission_token": receipt,
    })
    try:
        client.table("productivity_records").insert(payload, returning="minimal").execute()
        return True, receipt
    except Exception as exc:
        # Keep the assessment usable even if the database is temporarily unavailable.
        return False, str(exc)

# 5. Validation and preprocessing
def preprocess(x, cols, stats):
    """Same encoding as the notebook: get_dummies(drop_first=True), then float.
    Dummies are set by name, because get_dummies on a single row would drop them all."""
    row = dict.fromkeys(cols, 0.0)
    for k in [*NUMERIC, *FLAGS]:
        v = float(x[k])
        if k in NUMERIC and not stats[k]["min"] <= v <= stats[k]["max"]:
            raise ValueError(f"{LABELS[k]} is outside the training range")
        row[k] = v
    for k, (_, _, options) in CHOICES.items():
        if x[k] not in options:
            raise ValueError(f"Unknown value for {LABELS[k]}")
        if x[k] != options[0]:  # first category is the dropped baseline
            row[f"{k}_{x[k]}"] = 1.0
    if list(row) != cols:
        raise ValueError("Feature mismatch")
    return pd.DataFrame([row])

# 5. Recommendation engine (fixed rules, separate from the model)
def recommend(x):
    rules = [
        (x["stress_level"] >= 6, x["stress_level"] <= 3, "Stress",
         "List your tasks, pick three priorities and plan time to decompress.", "Your stress level is low."),
        (x["sleep_hours"] < 7, x["sleep_hours"] >= 7.5, "Sleep",
         "Aim for 7 or more hours with a fixed bedtime.", "You get a healthy amount of sleep."),
        (x["daily_social_media_time"] > 3, x["daily_social_media_time"] <= 1.5, "Social media",
         "Set app limits and keep your phone away during focus blocks.", "Your social media use is modest."),
        (x["work_hours_per_day"] > 9, 6 <= x["work_hours_per_day"] <= 9, "Work hours",
         "Protect a clear end to your day to support work-life balance.", "Your working day is a balanced length."),
        (x["job_satisfaction_score"] < 6, x["job_satisfaction_score"] >= 8, "Job satisfaction",
         "Write down what frustrates you and discuss one item with someone.", "You report high job satisfaction."),
        (x["days_feeling_burnout_per_month"] >= 6, x["days_feeling_burnout_per_month"] <= 1, "Burnout",
         "Review your workload and schedule recovery time. If it persists, talk to a professional.", "You rarely feel burnt out."),
        (x["breaks_during_work"] < 2, x["breaks_during_work"] >= 3, "Breaks",
         "Take a short break every 60 to 90 minutes.", "You take regular breaks."),
        (x["screen_time_before_sleep"] > 1.5, x["screen_time_before_sleep"] <= .5, "Evening screens",
         "Put screens away 30 to 60 minutes before bed.", "You limit screens before bed."),
    ]
    return ([f"{t}: {tip}" for bad, _, t, tip, _ in rules if bad],
            [good for bad, ok, _, _, good in rules if ok and not bad])

def level(score):
    if score < 4: return "Low Productivity", "#DC2626"
    if score < 7: return "Moderate Productivity", "#D97706"
    return "High Productivity", "#16A34A"

def show(k, v):
    if k in FLAGS: return "Yes" if v else "No"
    return "Prefer not to say" if v == "Unknown" else str(v)

# 6. PDF report
def make_pdf(r):
    s, buf = getSampleStyleSheet(), io.BytesIO()
    teal, navy, pale = colors.HexColor(TEAL), colors.HexColor(NAVY), colors.HexColor("#CCFBF1")
    s["Heading2"].textColor = teal
    P = lambda t, style="BodyText": Paragraph(t, s[style])
    name, color = level(r["score"])
    head = Drawing(460, 90)
    head.add(Rect(0, 0, 460, 90, fillColor=navy, strokeColor=None))
    head.add(String(18, 58, "Productivity AI  |  Assessment report", fontSize=15, fillColor=colors.white))
    head.add(String(18, 18, f"{r['score']:.2f} / 10", fontSize=28, fillColor=colors.white))
    head.add(String(190, 24, name, fontSize=13, fillColor=pale))
    bar = Drawing(460, 14)
    bar.add(Rect(0, 3, 460, 8, fillColor=pale, strokeColor=None))
    bar.add(Rect(0, 3, 46 * r["score"], 8, fillColor=colors.HexColor(color), strokeColor=None))
    table = Table([[LABELS[k], show(k, v)] for k, v in r["inputs"].items()], colWidths=[270, 190],
                  style=[("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, colors.HexColor("#F5F8F7")]),
                         ("LINEBELOW", (0, 0), (-1, -1), .3, pale)])
    story = [head, bar, P(f"Assessment date: {r['time']}"),
             P("Recommendations (rule-based)", "Heading2"),
             *[P("• " + t) for t in r["tips"] or ["No rule flagged an area of concern."]],
             P("Positive habits", "Heading2"), *[P("• " + t) for t in r["good"] or ["None flagged by these rules."]],
             P("Your answers", "Heading2"), table, P("About the model", "Heading2"),
             P("A Random Forest Regression model averages many decision trees to estimate the score."),
             Spacer(1, 12), P(DISCLAIMER, "Italic")]
    SimpleDocTemplate(buf, title="Productivity AI report").build(story)
    return buf.getvalue()

def card(col, title, text):
    col.markdown(f'<div class="card"><b>{title}</b>{text}</div>', unsafe_allow_html=True)

def go_to(page):
    st.session_state.page = page

def reset():
    for k in list(st.session_state):
        del st.session_state[k]

def cards(items):
    for c, (title, text) in zip(st.columns(len(items)), items):
        card(c, title, text)

def style(fig, height=360):
    fig.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font_color=INK, margin=dict(l=50, r=50, t=30, b=30))
    st.plotly_chart(fig, theme=None)

def importance(model, cols):
    top = pd.Series(model.feature_importances_, index=cols).nlargest(8).sort_values()
    style(go.Figure(go.Bar(x=top.values, y=[LABELS.get(k, k) for k in top.index], orientation="h", marker_color=TEAL)))
    st.caption("Overall predictive contribution across the training data. It is not causation and is not "
               "specific to any one person.")

def start_button():
    st.button("Start Assessment", type="primary", on_click=go_to, args=("Productivity Assessment",))

# 7. Dashboard
def dashboard():
    st.markdown('<div class="hero"><h1>Understand Your Productivity. Improve Your Life.</h1><p>Productivity AI uses '
                'machine learning to estimate your score out of 10 from your daily habits.</p></div>',
                unsafe_allow_html=True)
    start_button()
    r = st.session_state.get("result")
    if r:
        st.success(f"Your latest score is {r['score']:.2f}/10. Open My Results for details.")
    st.subheader("What you get")
    cards([("AI score", "A trained Random Forest estimates your productivity."),
           ("Practical advice", "Suggestions based on the habits you report."),
           ("PDF report", "A summary you can download and keep.")])
    st.subheader("How it works")
    cards([("1. Answer", "Four short steps, 18 questions."), ("2. Analyze", "The model reads your answers."),
           ("3. Score", "See your result out of 10."), ("4. Improve", "Act on your recommendations.")])
    st.info("No name or email is requested. Your answers are saved to the database only if you explicitly "
            "agree at the end of the assessment. If you do not agree, the app only uses them to calculate "
            "your score during this session.")

# 8 and 9. Step-by-step assessment and prediction
def field(k, stats, ans):
    if k not in st.session_state:  # restore after moving between steps
        if k in NUMERIC:
            st.session_state[k] = ans.get(k, (int if NUMERIC[k][2] else float)(stats[k]["median"]))
        else:
            st.session_state[k] = ans.get(k, False if k in FLAGS else None)
    if k in NUMERIC:
        _, label, whole, tip = NUMERIC[k]
        cast = int if whole else float
        ans[k] = st.slider(label, cast(stats[k]["min"]), cast(stats[k]["max"]), step=1 if whole else 0.01,
                           key=k, help=tip or None)
    elif k in CHOICES:
        _, label, options = CHOICES[k]
        ans[k] = st.selectbox(label, options, key=k, placeholder="Choose one", format_func=lambda v: show("", v))
    else:
        ans[k] = st.toggle(FLAGS[k][1], key=k)

def assessment(model, cols, stats):
    st.header("Productivity assessment")
    ans = st.session_state.setdefault("answers", {})
    names = list(STEPS)
    i = st.session_state.setdefault("step", 0)
    st.progress((i + 1) / len(names), text=f"Step {i + 1} of {len(names)}: {names[i]}")
    with st.container(border=True):
        st.caption("Sliders start at typical values, so adjust each one to match you.")
        grid = st.columns(2)
        for n, k in enumerate(STEPS[names[i]]):
            with grid[n % 2]:
                field(k, stats, ans)
    if i == len(names) - 1:
        st.checkbox(
            "I agree to save my answers and predicted score anonymously to help evaluate and improve this project.",
            key="consent_to_save",
            value=st.session_state.get("consent_to_save", False),
            help="No name or email is collected. You can use the app without agreeing to save your answers.",
        )

    back, _, forward = st.columns([1, 2, 1])
    back.button("Previous", disabled=i == 0, on_click=lambda: st.session_state.update(step=i - 1),
                width="stretch")
    last = i == len(names) - 1
    if forward.button("Get my score" if last else "Next", type="primary", width="stretch"):
        missing = [LABELS[k] for k in STEPS[names[i]] if ans[k] is None]
        if missing:
            st.error("Please choose: " + ", ".join(missing))
        elif not last:
            st.session_state.step = i + 1
            st.rerun()
        else:
            try:
                with st.spinner("Analyzing your answers…"):
                    score = round(float(model.predict(preprocess(ans, cols, stats))[0]), 2)
            except Exception as e:
                st.error(f"Could not calculate a score: {e}")
                return
            tips, good = recommend(ans)
            saved, save_message = (False, "Not saved: consent was not given.")
            if st.session_state.get("consent_to_save", False):
                saved, save_message = save_submission(ans, score)
            r = dict(score=score, inputs=dict(ans), tips=tips, good=good,
                     submission_token=(save_message if saved else None),
                     time=datetime.now().strftime("%Y-%m-%d %H:%M"),
                     saved_to_database=saved, save_message=save_message)
            st.session_state.result = r
            st.session_state.setdefault("history", []).append({"Time": r["time"], "Score": score})
            st.session_state.step = 0
            go_to("My Results")
            st.rerun()

# 10. Results
def results(model, cols, stats):
    st.header("My results")
    r = st.session_state.get("result")
    if not r:
        st.info("No score yet. Complete the assessment to see your results.")
        start_button()
        return
    x, (name, color) = r["inputs"], level(r["score"])
    if r.get("saved_to_database"):
        st.success("Your assessment was saved anonymously. Thank you for contributing.")
    elif r.get("save_message", "").startswith("Not saved"):
        st.info("Your answers were not saved. Your score is still available in this session.")
    elif r.get("save_message"):
        st.warning("Your score was calculated, but saving to the database failed: " + r["save_message"])
    left, right = st.columns([3, 2], vertical_alignment="center")
    with left:
        style(go.Figure(go.Indicator(mode="gauge+number", value=r["score"],
              number={"suffix": " / 10", "valueformat": ".2f"},
              gauge={"axis": {"range": [0, 10]}, "bar": {"color": TEAL}, "bgcolor": "white"})), 280)
    right.markdown(f'<span class="badge" style="border-left:8px solid {color}">{name}</span>', unsafe_allow_html=True)
    right.write("This is the model's estimate from your answers. Below 4 is low, 4 to below 7 is moderate, "
                "and 7 or above is high.")
    keys = ["sleep_hours", "stress_level", "daily_social_media_time", "work_hours_per_day"]
    for c, k in zip(st.columns(4), keys):
        c.metric(LABELS[k], f"{x[k]:g}", f"{x[k] - stats[k]['mean']:+.1f} vs average", delta_color="off")
    st.subheader("Recommendations")
    left, right = st.columns(2)
    left.markdown("**Areas to improve**")
    for t in r["tips"] or ["No rule flagged an area of concern."]:
        left.warning(t)
    right.markdown("**Positive habits**")
    for t in r["good"] or ["None flagged by these rules."]:
        right.success(t)
    st.caption("These come from fixed rules, not the model, and do not explain why you got this score.")
    # Always show the feedback section on My Results; never hide it behind a
    # database-save flag. Saving is enabled only when this assessment has a receipt.
    st.divider()
    st.subheader("Report your actual productivity")
    st.write("Rate how productive you actually felt. This is separate from the AI estimate.")
    if r.get("submission_token"):
        if r.get("actual_feedback_saved"):
            st.success("Your actual productivity score has already been saved for this assessment.")
        else:
            with st.form("actual_productivity_feedback", clear_on_submit=False):
                actual = st.slider("Your actual productivity (0–10)", 0.0, 10.0, 5.0, 0.5,
                                   key="actual_productivity_slider",
                                   help="Your own assessment, not the AI prediction.")
                feedback_ok = st.checkbox(
                    "I agree to save this self-reported score with my original anonymous assessment.",
                    key="actual_productivity_consent")
                submit_feedback = st.form_submit_button("Save my actual score", type="primary")
            if submit_feedback:
                if not feedback_ok:
                    st.warning("Please confirm consent before saving your score.")
                else:
                    client = get_supabase_client()
                    if client is None:
                        st.error("Supabase connection is not available. Check the URL and publishable key in secrets.toml.")
                    else:
                        try:
                            response = (client.table("productivity_records")
                                .update({"actual_productivity_score": float(actual)})
                                .eq("submission_token", r["submission_token"])
                                .eq("consent_to_save", True)
                                .select("submission_token,actual_productivity_score")
                                .execute())
                            # Verify that Supabase actually matched and updated one row.
                            if not response.data:
                                st.error("No matching saved assessment was updated. The feedback was not saved. "
                                         "Please start a new assessment and try again.")
                            else:
                                st.success("Your actual productivity score was saved successfully.")
                                r["actual_feedback_saved"] = True
                                st.session_state.result = r
                                try:
                                    from auto_retrain import maybe_retrain
                                    with st.spinner("Checking whether enough real feedback has accumulated for model training…"):
                                        retrain_status = maybe_retrain()
                                    if retrain_status.get("status") == "promoted":
                                        st.success(f"A better model was trained and activated. MAE improved from {retrain_status['old_mae']:.3f} to {retrain_status['new_mae']:.3f}.")
                                        st.cache_resource.clear()
                                        st.rerun()
                                    elif retrain_status.get("status") == "waiting":
                                        st.info(f"Feedback saved. Automatic training starts after {retrain_status['needed']} more real responses.")
                                    elif retrain_status.get("status") == "not_better":
                                        st.info("Feedback saved. The current model performed better, so it was kept unchanged.")
                                except Exception as train_exc:
                                    st.warning(f"Your feedback was submitted, but the automatic training check could not run: {train_exc}")
                        except Exception as exc:
                            st.error(f"Could not save your actual score: {exc}")
    else:
        st.warning("This result has no saved-assessment receipt, so it cannot be linked to a Supabase row. Start a new assessment, enable the anonymous-save checkbox, and calculate your score; then this form will be ready to save your actual score.")
    keys += ["job_satisfaction_score", "weekly_offline_hours"]
    radar = go.Figure()
    for who, values, shade in [("You", [x[k] for k in keys], TEAL),
                               ("Dataset average", [stats[k]["mean"] for k in keys], "#64748B")]:
        radar.add_scatterpolar(r=[(v - stats[k]["min"]) / (stats[k]["max"] - stats[k]["min"]) for k, v in zip(keys, values)],
                               theta=["Sleep", "Stress", "Social media", "Work", "Satisfaction", "Offline"],
                               fill="toself", name=who, line_color=shade)
    st.subheader("Your habits beside the dataset average")
    style(radar)
    st.caption("Each axis runs from the dataset minimum to maximum. Further out means more, not better.")
    st.subheader("Factors the model relies on most")
    importance(model, cols)
    st.download_button("Download PDF report", make_pdf(r), "productivity_report.pdf", "application/pdf", type="primary")
    st.write("Summary you can copy (no personal details):")
    st.code(f"My Productivity AI score: {r['score']:.2f}/10 ({name})", language=None)
    with st.expander("This session's history"):
        st.dataframe(pd.DataFrame(st.session_state.history), hide_index=True)
    st.button("Reset assessment and history", on_click=reset)

# 11. Analytics and About
def analytics(model, cols, stats):
    st.header("Analytics")
    st.write("Summary figures from the training dataset. These are not your personal results.")
    for c, k in zip(st.columns(3), ["sleep_hours", "work_hours_per_day", "daily_social_media_time"]):
        c.metric("Average " + LABELS[k].lower(), f"{stats[k]['mean']:.2f}")
    keys = [k for k in NUMERIC if k in stats]
    st.dataframe(pd.DataFrame([{"Measure": LABELS[k], "Minimum": stats[k]["min"], "Median": stats[k]["median"],
                                "Average": round(stats[k]["mean"], 2), "Maximum": stats[k]["max"]} for k in keys]),
                 hide_index=True)
    st.subheader("What the model relies on most")
    importance(model, cols)

def about():
    st.header("About the project")
    for title, text in [
        ("What it does", "Productivity AI estimates a productivity score from 18 answers about work and lifestyle."),
        ("Why it matters", "Looking at your habits together can help you choose what to try changing."),
        ("How machine learning is used", "A model learned patterns from a dataset of habits and productivity scores."),
        ("Random Forest Regression", "Many decision trees each predict a number, and the model averages them."),
        ("What the score means", "An estimate on a 10-point scale. One input is your own productivity rating."),
        ("Data and privacy", "Answers are stored anonymously in Supabase only when the user explicitly consents. "
         "The predicted score is not treated as a real productivity label and is not used by itself to retrain the model."),
        ("Limitations", DISCLAIMER)]:
        st.subheader(title)
        st.write(text)

# 12. QR code
def secret(name):
    try:
        return st.secrets.get(name, "")
    except Exception:
        return ""

def share():
    st.header("Share Productivity AI")
    url = secret("PUBLIC_URL")
    local = any(h in url for h in ("localhost", "127.0.0.1", "192.168."))
    if url.startswith("https://") and not local:
        buf = io.BytesIO()
        qrcode.make(url).save(buf, format="PNG")
        st.image(buf.getvalue(), width=260)
        st.write(url)
        st.download_button("Download QR code", buf.getvalue(), "productivity_ai_qr.png", "image/png")
    else:
        st.info("No public address yet. If you are running locally, generate the QR code again after deployment: "
                "set PUBLIC_URL in the app's secrets.")
    if secret("FEEDBACK_URL"):
        st.link_button("Send anonymous feedback", secret("FEEDBACK_URL"))

# 13. Sidebar, routing and footer
page = st.session_state.setdefault("page", "Dashboard")
with st.sidebar:
    st.title(":material/bolt: Productivity AI")
    st.caption("Understand Your Productivity")
    for name, icon in PAGES.items():
        st.button(name, icon=f":material/{icon}:", on_click=go_to, args=(name,), width="stretch",
                  type="primary" if name == page else "tertiary")
    st.divider()
    st.caption(f"Version {VERSION}")
try:
    assets = load_assets()
except Exception as e:
    st.error(f"The app could not load its model files: {e}")
    st.stop()
if page == "Dashboard": dashboard()
elif page == "Productivity Assessment": assessment(*assets)
elif page == "My Results": results(*assets)
elif page == "Analytics": analytics(*assets)
elif page == "About the Project": about()
else: share()
st.divider()
st.caption("Productivity AI. " + DISCLAIMER)
