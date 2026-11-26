// Example inputs are real records from each bundled public dataset (first row of the source file;
// readmission: an actual encounter readmitted within 30 days). They only pre-fill the form; predictions always come from the model.
export const EXAMPLES = {
  readmission: { age: "[70-80)", gender: "Male", admission_type: "Elective", admission_source: "Transfer from another facility",
    discharge_disposition: "Transferred to another facility", time_in_hospital: 6, num_lab_procedures: 31, num_procedures: 2,
    num_medications: 19, number_diagnoses: 6, number_outpatient: 0, number_emergency: 0, number_inpatient: 3,
    primary_diagnosis: "Circulatory", A1Cresult: "Not measured", max_glu_serum: "Not measured", insulin: "Steady",
    medication_change: "Yes", diabetes_medication: "Yes" },
  diabetes: { Pregnancies: 6, Glucose: 148, BloodPressure: 72, SkinThickness: 35, BMI: 33.6, DiabetesPedigreeFunction: 0.627, Age: 50 },
  heart: { age: 63, sex: "Male", cp: "Typical angina", trestbps: 145, chol: 233, fbs: "Yes", restecg: "Left ventricular hypertrophy",
    thalach: 150, exang: "No", oldpeak: 2.3, slope: "Downsloping", ca: 0, thal: "Fixed defect" },
  ckd: { age: 48, bp: 80, sg: 1.02, al: 1, su: 0, pc: "Normal", bu: 36, sc: 1.2, bgr: 121, hemo: 15.4, pcv: 44, wbcc: 7800, rbcc: 5.2, htn: "Yes", dm: "Yes", cad: "No", appet: "Good", pe: "No", ane: "No" },
  stroke: { gender: "Male", age: 67, hypertension: "No", heart_disease: "Yes", avg_glucose_level: 228.69, bmi: 36.6, smoking_status: "formerly smoked" },
  copd: { Sex: "Male", AgeCategory: "60-64", SmokerStatus: "Nonsmoker", BMI: 21.87, HasAsthma: "No", GeneralHealth: "Very good",
    PhysicalHealthDays: 0, DifficultyWalking: "No", PhysicalActivities: "Yes", HadHeartAttack: "No", HasAngina: "No" },
};
