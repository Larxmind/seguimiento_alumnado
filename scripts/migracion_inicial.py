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

# 1. Cargar los datasets crudos adicionales
    df_vle = pd.read_csv('datos_brutos/studentVle.csv')
    df_assessments = pd.read_csv('datos_brutos/studentAssessment.csv')

    # ==============================================================================
    # ⏱️ VENTANA DESLIZANTE DINÁMICA (Últimos 45 días)
    # ==============================================================================
    print("👉 Calculando ventana temporal dinámica (Últimos 45 días)...")
    
    # Calculamos dinámicamente el final y el inicio usando la telemetría como ancla
    ventana_fin = df_vle['date'].max() 
    ventana_inicio = ventana_fin - 45
    print(f"⏱️ Analizando ventana temporal: Del día {ventana_inicio} al {ventana_fin}")

    # 2. FILTRAMOS LOS DATASETS EN BRUTO (Usamos df_assessments, que es el CSV original)
    df_vle_filtrado = df_vle[(df_vle['date'] >= ventana_inicio) & (df_vle['date'] <= ventana_fin)]
    df_notas_filtrado = df_assessments[(df_assessments['date_submitted'] >= ventana_inicio) & (df_assessments['date_submitted'] <= ventana_fin)]

    print(f"✅ Telemetría procesada. Registros en la ventana: {len(df_vle_filtrado)}")
    print(f"✅ Evaluaciones procesadas. Entregas en la ventana: {len(df_notas_filtrado)}")

    # 3. AGRUPAMOS usando EXCLUSIVAMENTE los datos de la ventana
    print("👉 Agrupando métricas reales de los alumnos en la ventana reciente...")
    clics_agrupados = df_vle_filtrado.groupby('id_student')['sum_click'].sum().reset_index()
    clics_agrupados = clics_agrupados.rename(columns={'sum_click': 'total_clics'})
    
    entregas_agrupadas = df_notas_filtrado.groupby('id_student').agg(
        evaluaciones_entregadas=('id_assessment', 'count'),
        nota_media=('score', 'mean')
    ).reset_index()

    # 4. UNIMOS todo al dataset principal
    df_origen = df_origen.merge(clics_agrupados, on='id_student', how='left')
    df_origen = df_origen.merge(entregas_agrupadas, on='id_student', how='left')
    
    # 5. RELLENAMOS NULOS (Un nulo significa 0 actividad en los últimos 45 días)
    df_origen['total_clics'] = df_origen['total_clics'].fillna(0).astype(int)
    df_origen['evaluaciones_entregadas'] = df_origen['evaluaciones_entregadas'].fillna(0).astype(int)
    df_origen['nota_media'] = df_origen['nota_media'].fillna(0).astype(int)
        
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
        base_asistencia = min(clics / 50, 25) # Relación base
        ruido = np.random.normal(0, 5) # Añadimos ruido aleatorio (campana de Gauss)
        asistencia_final = int(base_asistencia + ruido)
        return max(0, min(asistencia_final, 30)) # Acotamos entre 0 y 30 días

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