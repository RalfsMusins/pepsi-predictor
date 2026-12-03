import datetime
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import streamlit as st
from streamlit_gsheets import GSheetsConnection

st.title("🥤 Grandma Pepsi Predictor")

conn = st.connection("gsheets", type=GSheetsConnection)
df = conn.read(ttl=0)

# Train algorithm using day, items listed, AND items missing
X = df[["day", "items_listed", "items_missing"]]
y = df["skip_tomorrow"]
model = DecisionTreeClassifier(max_depth=3, class_weight={0: 1, 1: 1.5})
model.fit(X, y)

# --- PREDICTION SECTION ---
st.header("1. At the Checkout Line?")
days = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]
today_index = datetime.datetime.today().weekday()

selected_day = st.selectbox("Day of the week", days, index=today_index)
day_num = days.index(selected_day)
listed_count = st.number_input(
    "Items on Grandma's list", min_value=1, max_value=50, value=5
)
missing_count = st.number_input(
    "Items out of stock / couldn't find", min_value=0, max_value=50, value=0
)

if st.button("Predict Pepsi Needs", type="primary"):
  prediction = model.predict([[day_num, listed_count, missing_count]])[0]
  if prediction == 1:
    st.success("🛒 **BUY 2 BOTTLES (4L)** — She probably won't send you tomorrow!")
  else:
    st.info("🛒 **BUY 1 BOTTLE (2L)** — You'll likely go back tomorrow anyway.")

# --- LOGGING SECTION ---
st.divider()
st.header("2. Log a Past Trip")
st.write("Teach the algorithm what actually happened so it gets smarter.")

with st.form("log_form"):
  log_day = st.selectbox("Which day was the shopping trip?", days)
  log_listed = st.number_input(
      "How many items were on that list?", min_value=1, max_value=50, value=5
  )
  log_missing = st.number_input(
      "How many items were missing/out of stock?",
      min_value=0,
      max_value=50,
      value=0,
  )
  did_skip = st.radio(
      "Did she skip sending you the NEXT day?",
      ["Yes (I needed 2 Pepsis)", "No (She sent me again)"],
  )

  if st.form_submit_button("Save to Google Sheet"):
    new_row = pd.DataFrame([{
        "day": days.index(log_day),
        "items_listed": log_listed,
        "items_missing": log_missing,
        "skip_tomorrow": 1 if "Yes" in did_skip else 0,
    }])
    updated_df = pd.concat([df, new_row], ignore_index=True)
    conn.update(data=updated_df)
    st.toast("Saved! The algorithm just got smarter.")
    st.rerun()
