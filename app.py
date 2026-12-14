import io
from datetime import datetime, timedelta
import fitz
import pandas as pd
from PIL import Image
from pydantic import BaseModel, Field
import streamlit as st
from google import genai
from google.genai import types

# 1. Define Strictly Standardized Clinical & Medicine Columns
class MedicineItem(BaseModel):
    date: str = Field(description="Standardized prescription date in YYYY-MM-DD format, or 'N/A'")
    doctor_name: str = Field(description="Doctor's full name in Title Case with 'Dr.' prefix, or 'N/A'")
    doctor_reg_no: str = Field(description="Doctor's medical registration or license number, or 'N/A'")
    patient_name: str = Field(description="Patient's full name in Title Case, or 'N/A'")
    patient_age: str = Field(description="Standardized age with unit (e.g., '35 Yrs', '8 Months'), or 'N/A'")
    patient_gender: str = Field(description="Strictly output ONLY 'Male', 'Female', 'Other', or 'N/A'")
    diagnosis: str = Field(description="Diagnosis or chief symptoms in Title Case separated by commas, or 'N/A'")
    lab_tests: str = Field(description="Recommended lab tests or scans separated by commas, or 'N/A'")
    follow_up_date: str = Field(description="Follow-up date standardized to YYYY-MM-DD, or 'N/A'")
    medicine_name: str = Field(description="Standardized medicine name with form prefix (e.g., Tab. Paracetamol)")
    dosage: str = Field(description="Standardized strength without spaces (e.g., '500mg', '5ml'), or 'N/A'")
    frequency: str = Field(description="Standardize ALL schedules into 1-0-1, 1-1-1, 1-0-0, 0-0-1, or SOS format, or 'N/A'")
    duration: str = Field(description="Convert all durations into total days (e.g., '7 Days', '30 Days'), or 'N/A'")
    instructions: str = Field(description="ONLY use 'After Food', 'Before Food', 'Empty Stomach', or 'N/A'")
    confidence_flag: str = Field(description="Write 'REVIEW NEEDED' if handwriting is unclear, otherwise 'OK'")

class PrescriptionData(BaseModel):
    items: list[MedicineItem]

def load_images_from_upload(uploaded_file):
    images = []
    if uploaded_file.name.lower().endswith(".pdf"):
        pdf_bytes = uploaded_file.read()
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            pix = page.get_pixmap(dpi=200)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            images.append((f"{uploaded_file.name} (Page {page_num + 1})", img))
    else:
        img = Image.open(uploaded_file)
        images.append((uploaded_file.name, img))
    return images

# 2. Page Setup & Private Session Storage
st.set_page_config(page_title="RxScan Pro | AI Prescription Extractor", layout="wide")
st.title("RxScan Pro: AI Prescription Extractor")
st.caption("Clinical Disclaimer: AI-extracted data must be verified by a qualified pharmacist or healthcare professional before dispensing.")

# Initialize private session log (isolated per browser user)
if "session_log" not in st.session_state:
    st.session_state["session_log"] = pd.DataFrame()

# Load API key securely from Server Secrets (or allow user input fallback)
server_api_key = st.secrets.get("GEMINI_API_KEY", "")

with st.sidebar:
    st.header("Workspace")
    if server_api_key:
        st.success("AI Engine Connected")
        api_key = server_api_key
    else:
        api_key = st.text_input("Enter Gemini API Key", type="password")

    st.markdown("---")
    st.subheader("Your Session Log")
    if not st.session_state["session_log"].empty:
        st.info(f"{len(st.session_state['session_log'])} rows in your current session")
        out_master = io.BytesIO()
        with pd.ExcelWriter(out_master, engine="openpyxl") as writer:
            st.session_state["session_log"].to_excel(writer, index=False, sheet_name="Session_Log")
        st.download_button(
            label="Download Complete Session (.xlsx)",
            data=out_master.getvalue(),
            file_name=f"Prescriptions_{datetime.now().strftime('%Y-%m-%d')}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
        )
        if st.button("Clear Session Data"):
            st.session_state["session_log"] = pd.DataFrame()
            st.session_state.pop("current_batch", None)
            st.rerun()
    else:
        st.caption("Upload prescriptions to build your downloadable Excel log.")

tab1, tab2 = st.tabs(["Extract Prescriptions", "Analytics Dashboard"])

# TAB 1: EXTRACT & VERIFY
with tab1:
    uploaded_files = st.file_uploader(
        "Upload Prescriptions (JPG, PNG, or PDF)",
        type=["jpg", "jpeg", "png", "pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files and api_key:
        if st.button("Extract & Standardize Data", type="primary"):
            client = genai.Client(api_key=api_key)
            all_extracted_rows = []
            pages_to_process = []

            for f in uploaded_files:
                pages_to_process.extend(load_images_from_upload(f))

            progress_bar = st.progress(0)

            for index, (source_label, image) in enumerate(pages_to_process):
                prompt = """
                You are a clinical data standardization specialist. Extract patient demographics, diagnosis, lab tests, follow-up date, doctor details, and EVERY prescribed medicine.
                Create a separate row for each medicine, repeating patient/doctor details on each row.
                Normalize all medical shorthand (BD, TDS, OD, HS, 1+0+1, x5d) into the exact schema formats.
                Mark confidence_flag as 'REVIEW NEEDED' if any handwriting is unclear.
                """

                try:
                    response = client.models.generate_content(
                        model="gemini-3.5-flash-lite",
                        contents=[image,prompt],
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=PrescriptionData,
                            temperature=0.0,
                        ),
                    )
                    parsed_data = PrescriptionData.model_validate_json(response.text)
                    for item in parsed_data.items:
                        row = item.model_dump()
                        row["source_file"] = source_label
                        all_extracted_rows.append(row)
                except Exception as e:
                    st.error(f"Error processing {source_label}: {e}")

                progress_bar.progress((index + 1) / len(pages_to_process))

            if all_extracted_rows:
                st.session_state["current_batch"] = pd.DataFrame(all_extracted_rows)
                st.success(f"Extracted {len(all_extracted_rows)} entries from {len(pages_to_process)} page(s).")

    if "current_batch" in st.session_state:
        st.subheader("Review & Edit Batch")
        edited_df = st.data_editor(
            st.session_state["current_batch"], num_rows="dynamic", use_container_width=True
        )

        if st.button("Add Verified Batch to Session Log", type="primary"):
            combined = pd.concat([st.session_state["session_log"], edited_df], ignore_index=True)
            before = len(combined)
            combined = combined.drop_duplicates(
                subset=["date", "doctor_name", "patient_name", "medicine_name"], keep="first"
            )
            st.session_state["session_log"] = combined
            st.success(f"Added to your session log ({before - len(combined)} duplicates skipped). Download anytime from the left sidebar.")

# TAB 2: ANALYTICS DASHBOARD
with tab2:
    df_master = st.session_state["session_log"]
    if df_master.empty:
        st.info("Extract and verify at least one prescription batch in Tab 1 to view your analytics.")
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Medicine Entries", len(df_master))
        m2.metric("Unique Patients", df_master[df_master["patient_name"] != "N/A"]["patient_name"].nunique())
        m3.metric("Unique Doctors", df_master[df_master["doctor_name"] != "N/A"]["doctor_name"].nunique())
        m4.metric("Needs Review", len(df_master[df_master["confidence_flag"] == "REVIEW NEEDED"]))

        st.markdown("---")
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Top 10 Prescribed Medicines")
            med_counts = df_master[df_master["medicine_name"] != "N/A"]["medicine_name"].value_counts().head(10)
            if not med_counts.empty:
                st.bar_chart(med_counts)
        with c2:
            st.subheader("Doctor-Wise Volume")
            doc_summary = (
                df_master[df_master["doctor_name"] != "N/A"]
                .groupby("doctor_name")
                .agg(Total_Medicines=("medicine_name", "count"), Unique_Patients=("patient_name", "nunique"))
                .reset_index()
            )
            if not doc_summary.empty:
                st.dataframe(doc_summary, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.subheader("Search Session Log")
        query = st.text_input("Search by Patient, Doctor, Diagnosis, or Medicine:")
        if query:
            mask = df_master.apply(lambda r: r.astype(str).str.contains(query, case=False).any(), axis=1)
            st.dataframe(df_master[mask], use_container_width=True, hide_index=True)
