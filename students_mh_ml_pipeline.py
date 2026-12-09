"""
Students Mental Health ML Pipeline
===================================

Machine learning pipeline for predicting mental health risk in students
based on demographic, academic, lifestyle, and social factors.

Dataset: Real student mental health survey (7,022 students, 20 features)
Target: Composite mental health score (derived from stress, depression, anxiety)

Author: Mental Health Analytics Team
Version: 1.0.0
"""

import pandas as pd
import numpy as np
import sqlite3
import json
from pathlib import Path
import sys
from typing import Dict, List
import warnings
warnings.filterwarnings('ignore')

BACKEND_DIR = Path(__file__).resolve().parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ml.pipeline import (  # noqa: E402
    Config,
    DataProcessor,
    MentalHealthPredictor,
    SHAP_AVAILABLE,
    print_evaluation_report,
)


# =============================================================================
# DATABASE INTEGRATION
# =============================================================================

def load_data_to_database(df: pd.DataFrame, db_path: str = Config.DATABASE_PATH):
    """Load CSV data into SQLite database"""
    conn = sqlite3.connect(db_path)
    
    print(f"\nLoading data to database: {db_path}")
    
    # Create composite score
    processor = DataProcessor()
    df = processor.create_target_variable(df)
    
    # Insert students
    for idx, row in df.iterrows():
        cursor = conn.cursor()
        
        # Insert student
        cursor.execute("""
            INSERT OR IGNORE INTO students (
                age, course, gender, cgpa, semester_credit_load, residence_type
            ) VALUES (?, ?, ?, ?, ?, ?)
        """, (
            int(row['Age']),
            row['Course'],
            row['Gender'],
            float(row['CGPA']) if pd.notna(row['CGPA']) else None,
            int(row['Semester_Credit_Load']),
            row['Residence_Type']
        ))
        
        student_id = cursor.lastrowid
        
        # Insert mental health assessment
        cursor.execute("""
            INSERT INTO mental_health_assessments (
                student_id, stress_level, depression_score, anxiety_score, 
                mental_health_score
            ) VALUES (?, ?, ?, ?, ?)
        """, (
            student_id,
            int(row['Stress_Level']),
            int(row['Depression_Score']),
            int(row['Anxiety_Score']),
            float(row['Mental_Health_Risk'])
        ))
        
        # Insert lifestyle factors
        cursor.execute("""
            INSERT INTO lifestyle_factors (
                student_id, sleep_quality, physical_activity, diet_quality
            ) VALUES (?, ?, ?, ?)
        """, (
            student_id,
            row['Sleep_Quality'],
            row['Physical_Activity'],
            row['Diet_Quality']
        ))
        
        # Insert social factors
        cursor.execute("""
            INSERT INTO social_factors (
                student_id, social_support, relationship_status, 
                substance_use, extracurricular_involvement
            ) VALUES (?, ?, ?, ?, ?)
        """, (
            student_id,
            row['Social_Support'],
            row['Relationship_Status'],
            row['Substance_Use'] if pd.notna(row['Substance_Use']) else 'Never',
            row['Extracurricular_Involvement']
        ))
        
        # Insert support services
        cursor.execute("""
            INSERT INTO support_services (
                student_id, counseling_service_use
            ) VALUES (?, ?)
        """, (
            student_id,
            row['Counseling_Service_Use']
        ))
        
        # Insert medical history
        cursor.execute("""
            INSERT OR IGNORE INTO medical_history (
                student_id, family_history_mental_health, chronic_illness
            ) VALUES (?, ?, ?)
        """, (
            student_id,
            1 if row['Family_History'] == 'Yes' else 0,
            1 if row['Chronic_Illness'] == 'Yes' else 0
        ))
        
        # Insert stress factors
        cursor.execute("""
            INSERT INTO stress_factors (
                student_id, financial_stress
            ) VALUES (?, ?)
        """, (
            student_id,
            int(row['Financial_Stress'])
        ))
        
        if idx % 1000 == 0:
            print(f"  Processed {idx} records...")
    
    conn.commit()
    conn.close()
    print(f"✓ Loaded {len(df)} records to database")


def store_predictions(predictions: List[Dict], 
                     student_ids: List[int],
                     db_path: str = Config.DATABASE_PATH):
    """Store model predictions to database"""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    for student_id, pred in zip(student_ids, predictions):
        cursor.execute("""
            INSERT INTO ml_predictions (
                student_id, predicted_stress_level, composite_mental_health_score,
                risk_level, top_risk_factor, feature_importance_json,
                model_version, confidence_score
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            student_id,
            pred['mental_health_risk_score'] * 5,  # Convert back to 0-5 scale
            pred['mental_health_risk_score'],
            pred['risk_level'],
            pred['top_risk_factor'],
            json.dumps(pred['feature_importance']),
            pred['model_version'],
            0.85  # Placeholder confidence
        ))
    
    conn.commit()
    conn.close()
    print(f"✓ Stored {len(predictions)} predictions to database")


def main():
    """Main execution pipeline"""
    
    print("="*70)
    print("STUDENTS MENTAL HEALTH ML PIPELINE")
    print("="*70)
    
    # Load data
    print("\n1. Loading dataset...")
    df = pd.read_csv(Config.DATASET_PATH)
    print(f"   ✓ Loaded {len(df)} students")
    
    # Train model
    print("\n2. Training model...")
    model = MentalHealthPredictor()
    metrics = model.train(df, use_cross_validation=True)
    
    # Print evaluation
    print_evaluation_report(metrics)
    
    # Save model
    print("\n3. Saving model...")
    model.save()
    
    # Example predictions
    print("\n4. Example Predictions:")
    print("-" * 70)
    sample_students = df.head(5)
    predictions = model.predict(sample_students, return_shap=SHAP_AVAILABLE)
    
    for i, pred in enumerate(predictions):
        print(f"\nStudent {i+1}:")
        print(f"  Risk Score: {pred['mental_health_risk_score']:.3f}")
        print(f"  Risk Level: {pred['risk_level']}")
        print(f"  Top Factor: {pred['top_risk_factor']}")
    
    # Feature importance
    print("\n5. Top 10 Risk Factors:")
    print("-" * 70)
    importance = predictions[0]['feature_importance']
    for i, (feat, imp) in enumerate(list(importance.items())[:10], 1):
        print(f"  {i:2}. {feat:40} {imp:.4f}")
    
    print("\n" + "="*70)
    print("Pipeline execution complete!")
    print("="*70)
    
    return model, metrics, predictions


if __name__ == "__main__":
    model, metrics, predictions = main()
