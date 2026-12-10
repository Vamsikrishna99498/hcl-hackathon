"""ResearchIQ Streamlit UI (Library / Ask / Evaluation). Owner: P3. Skeleton placeholder."""

import streamlit as st

st.set_page_config(page_title="ResearchIQ", layout="wide")
st.title("ResearchIQ")
library, ask, evaluation = st.tabs(["Library", "Ask", "Evaluation"])
with ask:
    st.info("UI under construction (P3). Use researchiq.schemas.example_answer() as fake data.")
