import streamlit as st
import pandas as pd
import numpy as np
import pickle

st.set_page_config(page_title="Hệ Thống AI Chẩn Đoán Tiểu Đường", page_icon="🩺", layout="centered")

with open('model.pkl', 'rb') as model_file:
    model = pickle.load(model_file)
with open('scaler.pkl', 'rb') as scaler_file:
    scaler = pickle.load(scaler_file)

column_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']

st.title("🩺 Hệ Thống AI Dự Đoán Nguy Cơ Tiểu Đường")
st.write("Vui lòng nhập chính xác các chỉ số lâm sàng dưới đây để nhận kết quả phân tích từ trí tuệ nhân tạo.")
st.markdown("---")

col1, col2 = st.columns(2)
with col1:
    pregnancies = st.number_input("1. Số lần mang thai (Nam nhập 0):", min_value=0, max_value=20, value=0)
    glucose     = st.number_input("2. Nồng độ Glucose (mg/dL):", min_value=0.0, max_value=300.0, value=120.0)
    blood_press = st.number_input("3. Huyết áp tâm trương (mm Hg):", min_value=0.0, max_value=200.0, value=70.0)
    skin_thick  = st.number_input("4. Độ dày nếp gấp da tay (mm):", min_value=0.0, max_value=100.0, value=20.0)

with col2:
    insulin     = st.number_input("5. Chỉ số Insulin (mu U/ml):", min_value=0.0, max_value=900.0, value=80.0)
    bmi         = st.number_input("6. Chỉ số khối cơ thể BMI:", min_value=0.0, max_value=70.0, value=25.0)
    pedigree    = st.number_input("7. Chỉ số di truyền gia đình:", min_value=0.0, max_value=3.0, value=0.5, step=0.01)
    age         = st.number_input("8. Tuổi bệnh nhân:", min_value=1, max_value=120, value=30)

st.markdown("---")

if st.button("🚀 BẮT ĐẦU CHẨN ĐOÁN VỚI AI"):
    patient_data = pd.DataFrame([[pregnancies, glucose, blood_press, skin_thick, insulin, bmi, pedigree, age]], columns=column_names)
    patient_scaled = scaler.transform(patient_data)

    prediction = model.predict(patient_scaled)[0]
    probability = model.predict_proba(patient_scaled)[0]

    if prediction == 1:
        st.warning(f"⚠️ **CẢNH BÁO NGUY CƠ CAO:** AI nhận định bệnh nhân này có khả năng mắc bệnh tiểu đường lên tới **{probability[1]*100:.2f}%**.")
    else:
        st.success(f"✅ **AN TÂM - NGUY CƠ THẤP:** Các chỉ số hiện tại nằm trong phạm vi an toàn. Độ tin cậy: **{probability[0]*100:.2f}%**.")
