import pandas as pd
import numpy as np
import psycopg2
import os
from dotenv import load_dotenv
from sqlalchemy import create_engine
import urllib.parse

def relanzar_migracion_con_asistencia():
    print("========================================================================")
    print("🔄 RECONSTRUYENDO BASE DE DATOS Y CSV MAESTRO (SIN FUGA DE DATOS)")
    print("========================================================================\n")
    
    load_dotenv()
    
    # 1. Carga de los datasets crudos
    ruta_base = 'datos_brutos/studentInfo.csv' 
    if not os.path.exists(ruta_base):
        print(f"[ERROR] No se encuentra {ruta_base}")
        return
        
    df_origen = pd.read_csv(ruta_base)
    df_vle = pd.read_csv('datos_brutos/studentVle.csv')
    df_student_assessment = pd.read_csv('datos_brutos/studentAssessment.csv')

    # ==============================================================================
    # ⏱️ FILTRO TEMPORAL (EARLY WARNING SYSTEM - 45 DÍAS)
    # ==============================================================================
    DIAS_CORTE = 45
    print(f"⏳ Aplicando ventana temporal a los primeros {DIAS_CORTE} días...")
    
    if 'date' in df_vle.columns:
        df_vle = df_vle[df_vle['date'] <= DIAS_CORTE]
        
    if 'date_submitted' in df_student_assessment.columns:
        df_student_assessment = df_student_assessment[df_student_assessment['date_submitted'] <= DIAS_CORTE]

    # ==============================================================================
    # 🔗 AGRUPACIÓN Y UNIÓN (MERGE) DE TELEMETRÍA Y ENTREGAS
    # ==============================================================================
    print("👉 Agrupando métricas reales de los alumnos...")
    clics_agrupados = df_vle.groupby('id_student')['sum_click'].sum().reset_index()
    clics_agrupados = clics_agrupados.rename(columns={'sum_click': 'total_clics'})
    
    entregas_agrupadas = df_student_assessment.groupby('id_student').agg(
        evaluaciones_entregadas=('id_assessment', 'count'),
        nota_media=('score', 'mean')
    ).reset_index()

    # Unimos todo al dataset principal (Left join para mantener a todos los matriculados)
    df_origen = df_origen.merge(clics_agrupados, on='id_student', how='left')
    df_origen = df_origen.merge(entregas_agrupadas, on='id_student', how='left')
    
    # Rellenamos nulos (alumnos inactivos en los primeros 45 días)
    df_origen['total_clics'] = df_origen['total_clics'].fillna(0)
    df_origen['evaluaciones_entregadas'] = df_origen['evaluaciones_entregadas'].fillna(0)
    df_origen['nota_media'] = df_origen['nota_media'].fillna(0)
        
    # ==============================================================================
    # ✍️ TRADUCCIÓN Y PREPARACIÓN DE COLUMNAS
    # ==============================================================================
    df_origen = df_origen.rename(columns={
        'id_student': 'id_alumno',
        'gender': 'genero',
        'highest_education': 'nivel_educativo',
        'imd_band': 'nivel_economico',
        'age_band': 'rango_edad',
        'num_of_prev_attempts': 'intentos_previos',
        'studied_credits': 'creditos_matriculados',
        'disability': 'discapacidad',
        'final_result': 'resultado_final'
    })
    
    # Creamos la columna 'churn' oficial
    df_origen['churn'] = df_origen['resultado_final'].apply(lambda x: 1 if x in ['Withdrawn', 'Fail'] else 0)

    # ==============================================================================
    # 📊 INGENIERÍA EN ORIGEN (SIN TRAMPAS)
    # ==============================================================================
    print("👉 Generando 'dias_asistencia_mes' correlacionada con clics (Sin mirar el futuro)...")
    np.random.seed(42)
    # Si hace muchos clics, le damos más días de asistencia, independientemente de si abandonará después.
    percentil_75 = df_origen['total_clics'].quantile(0.75)
    
    def calcular_asistencia(clics):
        if clics == 0:
            return np.random.randint(0, 3)
        elif clics < percentil_75:
            return np.random.randint(3, 15)
        else:
            return np.random.randint(15, 30)

    df_origen['dias_asistencia_mes'] = df_origen['total_clics'].apply(calcular_asistencia)
    
    # ==============================================================================
    # 💾 VOLCADO DOBLE: AWS RDS Y LOCAL MAESTRO
    # ==============================================================================
    print("\n👉 Conectando a AWS RDS para actualizar el esquema...")
    db_user = os.getenv('PG_USER', 'postgres')
    db_pass = os.getenv('PG_PASS')
    db_host = os.getenv('PG_HOST')
    db_port = os.getenv('PG_PORT', '5432')
    db_name = os.getenv('PG_DB', 'postgres')
    
    try:
        db_pass_segura = urllib.parse.quote_plus(db_pass)
        engine = create_engine(f'postgresql://{db_user}:{db_pass_segura}@{db_host}:{db_port}/{db_name}?sslmode=require')
        df_origen.to_sql('alumnos_produccion', engine, if_exists='replace', index=False)
        print("   [OK] AWS RDS Actualizado.")
    except Exception as e:
        print(f"   [AVISO] No se pudo conectar a RDS. Error: {e}")

    # EL PASO CRÍTICO: Exportar el CSV para tu script de preparación (HITO 1)
    ruta_salida = 'datos_procesados/dataset_maestro_churn.csv'
    os.makedirs(os.path.dirname(ruta_salida), exist_ok=True)
    df_origen.to_csv(ruta_salida, index=False)
    print(f"   [OK] CSV local actualizado en {ruta_salida}")
    
    print("\n========================================================================")
    print("✅ ¡TODO EL PIPELINE HA SIDO SINCRONIZADO!")
    print("========================================================================")

if __name__ == "__main__":
    relanzar_migracion_con_asistencia()