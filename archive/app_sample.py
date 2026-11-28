
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="ClassSense", page_icon="🎓", layout="wide")

# Sample data later this comes from the database
START_CLASSES = {
    "BSCS-8A": ["Ali Raza", "Sara Khan", "Hamza Iqbal", "Ayesha Noor", "Bilal Ahmed"],
    "BSCS-6B": ["Zain Ali", "Hina Shah", "Usman Tariq"],
}


def sample_engagement(minutes=30):
    rng = np.random.default_rng(1)
    values = np.clip(70 + np.cumsum(rng.normal(0, 4, minutes)), 30, 95)
    return pd.DataFrame({"minute": range(minutes), "engagement %": values}).set_index("minute")


def sample_alerts():
    return pd.DataFrame({
        "time": ["10:12", "10:31", "10:44"],
        "type": ["Possible phone use"] * 3,
        "confidence": [0.82, 0.74, 0.91],
    })


# ---------- Memory ----------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.classes = {k: list(v) for k, v in START_CLASSES.items()}

# ---------- Login screen ----------
if not st.session_state.logged_in:
    st.title("ClassSense")
    st.write("Intelligent Insights for Smarter Classrooms")
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")
    if st.button("Log in"):
        if username == "teacher" and password == "class123":
            st.session_state.logged_in = True
            st.rerun()
        else:
            st.error("Wrong username or password")
    st.stop()

# ---------- Sidebar ----------
st.sidebar.title("🎓 ClassSense")
page = st.sidebar.radio("Go to", ["Home", "Live monitor", "Roster", "Reports"])
class_name = st.sidebar.selectbox("Class", list(st.session_state.classes))
students = st.session_state.classes[class_name]

if st.sidebar.button("Log out"):
    st.session_state.logged_in = False
    st.rerun()

st.info("Results are advisory only. The teacher makes the final decision.")

# ---------- Pages ----------
if page == "Home":
    st.header("Welcome, teacher")
    st.write(f"Selected class: **{class_name}**")
    col1, col2 = st.columns(2)
    col1.metric("Students in class", len(students))
    col2.metric("Classes", len(st.session_state.classes))
    st.subheader("Students")
    st.table(pd.DataFrame({"No.": range(1, len(students) + 1), "Name": students}).set_index("No."))

elif page == "Live monitor":
    st.header(f"Live monitor - {class_name}")
    alerts = sample_alerts()
    c1, c2, c3 = st.columns(3)
    c1.metric("Class engagement", "72 %", "+3 %")
    c2.metric("Phone alerts", len(alerts))
    c3.metric("Students", len(students))
    st.caption("Sample data. Real webcam results come in a later step.")
    st.subheader("Engagement over time")
    st.line_chart(sample_engagement())
    st.subheader("Phone alerts")
    st.dataframe(alerts, hide_index=True)

elif page == "Roster":
    st.header(f"Roster - {class_name}")
    for student in list(students):
        name_col, button_col = st.columns([4, 1])
        name_col.write(student)
        if button_col.button("Delete", key=f"del_{class_name}_{student}"):
            students.remove(student)
            st.rerun()
    st.divider()
    new_name = st.text_input("New student name")
    if st.button("Add student"):
        if new_name.strip():
            students.append(new_name.strip())
            st.rerun()
        else:
            st.warning("Please type a name first.")

elif page == "Reports":
    st.header("Past sessions")
    sessions = pd.DataFrame({
        "date": ["2026-10-12", "2026-10-14"],
        "class": [class_name, class_name],
        "average engagement %": [68, 74],
        "phone alerts": [5, 3],
    })
    st.dataframe(sessions, hide_index=True)
    st.download_button("Download report (CSV)", sessions.to_csv(index=False), "report.csv", "text/csv")
