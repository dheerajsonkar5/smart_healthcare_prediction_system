#streamlit run final_app.py


import pandas as pd
import streamlit as st
import joblib
import numpy as np
import os

st.set_page_config(page_title="Smart Healthcare System", layout="centered")
st.title("🩺 Smart Healthcare Prediction System")
st.write("Machine Learning based Health Prediction for multiple diseases.")

# Sidebar
option = st.sidebar.selectbox("Choose Disease",
                              ["Diabetes", "Heart Disease", "Liver Disease", "Covid-19"])

# Load model function using joblib (robust)
def load_model(path):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    return joblib.load(path)   # returns (scaler, model)

# ----------------- Diabetes -----------------
if option == "Diabetes":
    st.header("Diabetes Prediction Form")
    preg = st.number_input("Pregnancies", 0, 20, 1)
    glucose = st.number_input("Glucose Level", 0, 300, 120)
    bp = st.number_input("Blood Pressure", 0, 200, 80)
    skin = st.number_input("Skin Thickness", 0, 100, 20)
    insulin = st.number_input("Insulin Level", 0, 900, 85)
    bmi = st.number_input("BMI", 0.0, 50.0, 25.0)
    dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
    age = st.number_input("Age", 1, 120, 30)

    if st.button("Predict Diabetes"):
        try:
            scaler, model = load_model("models/diabetes_model.pkl")
            input_data = np.array([[preg, glucose, bp, skin, insulin, bmi, dpf, age]])
            st.write("DEBUG: scaler expects:", getattr(scaler, "n_features_in_", None))
            st.write("DEBUG: input shape:", input_data.shape)
            scaled = scaler.transform(input_data)
            res = model.predict(scaled)
            st.success("✅ Positive Diabetes" if res[0] == 1 else "❌ Negative Diabetes")
        except Exception as e:
            st.error(f"Error: {e}")

# ----------------- Heart Disease -----------------
elif option == "Heart Disease":
    st.header("Heart Disease Prediction Form")
    age = st.number_input("Age", 1, 120, 40)
    sex = st.selectbox("Sex", [0, 1])
    cp = st.number_input("Chest Pain Type", 0, 3, 0)
    trestbps = st.number_input("Resting Blood Pressure", 0, 200, 120)
    chol = st.number_input("Cholesterol", 0, 600, 200)
    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])
    restecg = st.number_input("Rest ECG", 0, 2, 1)
    thalach = st.number_input("Max Heart Rate", 50, 250, 150)
    exang = st.selectbox("Exercise Induced Angina", [0, 1])
    oldpeak = st.number_input("Oldpeak", 0.0, 10.0, 1.0)
    slope = st.number_input("Slope", 0, 2, 1)
    ca = st.number_input("Major Vessels", 0, 4, 0)
    thal = st.number_input("Thal (0-3)", 0, 3, 2)

    if st.button("Predict Heart Disease"):
        try:
            scaler, model = load_model("models/heart_model.pkl")
            input_data = np.array([[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]])
            st.write("DEBUG: scaler expects:", getattr(scaler, "n_features_in_", None))
            st.write("DEBUG: input shape:", input_data.shape)
            scaled = scaler.transform(input_data)
            res = model.predict(scaled)
            st.success("❤️ Heart Disease Detected" if res[0] == 1 else "💚 No Heart Disease")
        except Exception as e:
            st.error(f"Error: {e}")

# ----------------- Liver Disease -----------------
elif option == "Liver Disease":
    st.header("Liver Disease Prediction Form")
    age = st.number_input("Age", 1, 120, 40)
    gender = st.selectbox("Gender (0=Female,1=Male)", [0, 1])
    tb = st.number_input("Total Bilirubin", 0.0, 10.0, 1.0)
    db = st.number_input("Direct Bilirubin", 0.0, 5.0, 0.5)
    alkphos = st.number_input("Alkaline Phosphotase", 50, 3000, 200)
    sgpt = st.number_input("SGPT", 0, 2000, 30)
    sgot = st.number_input("SGOT", 0, 2000, 30)
    tp = st.number_input("Total Proteins", 0.0, 10.0, 6.5)
    alb = st.number_input("Albumin", 0.0, 6.0, 3.5)
    agr = st.number_input("Albumin and Globulin Ratio", 0.0, 3.0, 1.0)

    if st.button("Predict Liver Disease"):
        try:
            scaler, model = load_model("models/liver_model.pkl")
            input_data = np.array([[age, gender, tb, db, alkphos, sgpt, sgot, tp, alb, agr]])
            st.write("DEBUG: scaler expects:", getattr(scaler, "n_features_in_", None))
            st.write("DEBUG: input shape:", input_data.shape)
            scaled = scaler.transform(input_data)
            res = model.predict(scaled)
            st.success("🧪 Liver Disease Detected" if res[0] == 1 else "🧬 No Liver Disease")
        except Exception as e:
            st.error(f"Error: {e}")

# ----------------- Covid-19 -----------------

# elif option == "Covid-19":
#     st.header("Covid-19 Prediction Form")

#     fever = st.number_input("Fever (in °F)", 90, 110, 98)
#     cough = st.selectbox("Cough", ["No", "Yes"])
#     tiredness = st.selectbox("Tiredness", ["No", "Yes"])
#     loss_taste_smell = st.selectbox("Loss of Taste or Smell", ["No", "Yes"])
#     breathing = st.selectbox("Difficulty in Breathing", ["No", "Yes"])

#     # Convert categorical inputs to numeric
#     cough = 1 if cough == "Yes" else 0
#     tiredness = 1 if tiredness == "Yes" else 0
#     loss_taste_smell = 1 if loss_taste_smell == "Yes" else 0
#     breathing = 1 if breathing == "Yes" else 0

#     if st.button("Predict Covid-19"):
#         scaler, model = load_model("models/covid_model.pkl")

#         import pandas as pd
#         features = ['Fever', 'Cough', 'Fatigue', 'LossTasteSmell', 'DifficultyBreathing']
#         input_df = pd.DataFrame([[fever, cough, tiredness, loss_taste_smell, breathing]], columns=features)

#         # Scale the data safely
#         scaled_data = scaler.transform(input_df)

#         # Predict
#         result = model.predict(scaled_data)
#         st.success("☣️ Covid-19 Positive" if result[0] == 1 else "✅ Covid-19 Negative")
# ----------------- Covid-19 -----------------
elif option == "Covid-19":
    st.header("🦠 Covid-19 Prediction Form")

    col1, col2 = st.columns(2)
    
    with col1:
        fever = st.number_input("Fever (in °F)", 90, 110, 98)
        cough = st.selectbox("Cough", ["No", "Yes"])
        tiredness = st.selectbox("Tiredness", ["No", "Yes"])
        
    with col2:
        loss_taste_smell = st.selectbox("Loss of Taste or Smell", ["No", "Yes"])
        breathing = st.selectbox("Difficulty in Breathing", ["No", "Yes"])
        exposure = st.selectbox("Recent Exposure to COVID", ["No", "Yes"])

    # Convert to numeric
    cough = 1 if cough == "Yes" else 0
    tiredness = 1 if tiredness == "Yes" else 0
    loss_taste_smell = 1 if loss_taste_smell == "Yes" else 0
    breathing = 1 if breathing == "Yes" else 0
    exposure = 1 if exposure == "Yes" else 0

    if st.button("🔍 Predict Covid-19"):
        try:
            scaler, model = load_model("models/covid_model.pkl")
            
            features = ['Fever', 'Cough', 'Fatigue', 'LossTasteSmell', 'DifficultyBreathing']
            input_df = pd.DataFrame([[fever, cough, tiredness, loss_taste_smell, breathing]], columns=features)

            scaled_data = scaler.transform(input_df)
            
            # Get probability
            probability = model.predict_proba(scaled_data)[0]
            covid_positive_prob = probability[1] * 100  # Convert to percentage
            
            # Determine risk level
            if covid_positive_prob >= 80:
                risk_level = "🔴 HIGH RISK"
                color = "red"
            elif covid_positive_prob >= 50:
                risk_level = "🟡 MEDIUM RISK" 
                color = "orange"
            else:
                risk_level = "🟢 LOW RISK"
                color = "green"

            # Display Results
            st.markdown("---")
            st.subheader("📊 Prediction Results")
            
            # Probability Gauge
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                st.metric(label="COVID-19 Probability", value=f"{covid_positive_prob:.1f}%")
                st.progress(int(covid_positive_prob))
                st.markdown(f"**Risk Level:** <span style='color:{color}'>{risk_level}</span>", unsafe_allow_html=True)
            
            # Final Prediction
            if covid_positive_prob > 50:
                st.error(f"☣️ **COVID-19 POSITIVE** (Confidence: {covid_positive_prob:.1f}%)")
            else:
                st.success(f"✅ **COVID-19 NEGATIVE** (Confidence: {100-covid_positive_prob:.1f}%)")

            # Prevention Suggestions
            st.markdown("---")
            st.subheader("🛡️ Prevention Suggestions")
            
            if covid_positive_prob > 70:
                st.warning("**🚨 IMMEDIATE ACTION REQUIRED:**")
                st.write("""
                - 🏥 **Consult doctor immediately**
                - 🏠 **Self-isolate for 14 days**
                - 😷 **Wear mask at all times**
                - 🌡️ **Monitor temperature regularly**
                - 💊 **Take prescribed medication**
                - 🚫 **Avoid public places**
                """)
            elif covid_positive_prob > 40:
                st.info("**⚠️ PRECAUTIONARY MEASURES:**")
                st.write("""
                - 🏠 **Home quarantine recommended**
                - 🧪 **Get COVID test done**
                - 😷 **Wear mask in public**
                - 🧼 **Wash hands frequently**
                - 📞 **Consult telemedicine service**
                - 🍎 **Boost immunity with healthy diet**
                """)
            else:
                st.success("**💡 GENERAL PREVENTION:**")
                st.write("""
                - 😷 **Wear mask in crowded places**
                - 🧼 **Maintain hand hygiene**
                - 📏 **Practice social distancing**
                - 💉 **Get vaccinated**
                - 🏃 **Maintain healthy lifestyle**
                - 🌬️ **Ensure proper ventilation**
                """)

            # Doctor Guidance
            st.markdown("---")
            st.subheader("👨‍⚕️ Doctor Guidance")
            
            if covid_positive_prob > 70:
                st.error("""
                **🔴 URGENT MEDICAL ATTENTION NEEDED:**
                - Visit nearest COVID care center
                - Get RT-PCR test immediately
                - Monitor oxygen saturation levels
                - Seek emergency care if breathing difficulty increases
                """)
            elif covid_positive_prob > 40:
                st.warning("""
                **🟡 MEDICAL CONSULTATION RECOMMENDED:**
                - Consult physician within 24 hours
                - Consider getting Rapid Antigen Test
                - Monitor symptoms daily
                - Keep emergency contacts ready
                """)
            else:
                st.info("""
                **🟢 ROUTINE PRECAUTIONS:**
                - Regular health checkups
                - Follow COVID appropriate behavior
                - Maintain vaccination schedule
                - Stay informed about local guidelines
                """)

            # Risk Factors Analysis
            st.markdown("---")
            st.subheader("📈 Risk Factors Analysis")
            
            risk_factors = []
            if fever >= 100: risk_factors.append(f"Fever ({fever}°F)")
            if cough: risk_factors.append("Cough")
            if tiredness: risk_factors.append("Fatigue") 
            if loss_taste_smell: risk_factors.append("Loss of Taste/Smell")
            if breathing: risk_factors.append("Breathing Difficulty")
            if exposure: risk_factors.append("Recent Exposure")
            
            if risk_factors:
                st.write("**Identified Risk Factors:**")
                for factor in risk_factors:
                    st.write(f"• {factor}")
            else:
                st.write("**No significant risk factors identified** ✅")

        except Exception as e:
            st.error(f"Error during prediction: {e}")

