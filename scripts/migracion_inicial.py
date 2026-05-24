import pandas as pd
import numpy as np
import psycopg2
import os
from dotenv import load_dotenv
from sqlalchemy import create_engine
import urllib.parse

def relanzar_migracion_con_asistencia():
    print("========================================================================")
    print("🔄 RECONSTRUYENDO BASE DE DATOS RDS CON MÉTRICA DE ASISTENCIA DIGITAL")
    print("========================================================================\n")
    
    load_dotenv()
    
    # 1. Carga del dataset crudo original de perfiles (OULAD)
    ruta_base = 'datos_legacy/studentInfo.csv' 
    if not os.path.exists(ruta_base):
        print(f"[ERROR] No se encuentra el archivo base en {ruta_base}")
        return
        
    df_origen = pd.read_csv(ruta_base)
    
    # 1.5. TRADUCCIÓN DE COLUMNAS AL ESPAÑOL (Mapeo OULAD -> Producción)
    # Así nos aseguramos de que RDS tenga exactamente la estructura que espera tu ETL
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
    
    # 2. INGENIERÍA EN ORIGEN: Inyección probabilística de la Asistencia Digital
    print("👉 Generando métrica nativa 'dias_asistencia_mes'...")
    np.random.seed(42)
    df_origen['dias_asistencia_mes'] = 0
    
    # Alumnos con perfil de abandono (Withdrawn / Fail): Asistencia baja
    cond_abandono = df_origen['resultado_final'].isin(['Withdrawn', 'Fail'])
    df_origen.loc[cond_abandono, 'dias_asistencia_mes'] = np.random.negative_binomial(n=2, p=0.3, size=cond_abandono.sum())
    
    # Alumnos con perfil activo (Pass / Distinction): Asistencia alta
    cond_activos = ~cond_abandono
    df_origen.loc[cond_activos, 'dias_asistencia_mes'] = 30 - np.random.negative_binomial(n=3, p=0.3, size=cond_activos.sum())
    
    # Acotación y tipado correcto para base de datos
    df_origen['dias_asistencia_mes'] = df_origen['dias_asistencia_mes'].clip(0, 30).astype(int)
    
    # 3. CONEXIÓN Y VOLCADO A AWS RDS PERSONAL
    print("\n👉 Conectando a AWS RDS para actualizar el esquema...")
    db_user = os.getenv('PG_USER', 'postgres')
    db_pass = os.getenv('PG_PASS')
    db_host = os.getenv('PG_HOST')
    db_port = os.getenv('PG_PORT', '5432')
    db_name = os.getenv('PG_DB', 'postgres')
    
    db_pass_segura = urllib.parse.quote_plus(db_pass)
    engine = create_engine(f'postgresql://{db_user}:{db_pass_segura}@{db_host}:{db_port}/{db_name}?sslmode=require')
    
    # Volcamos sustituyendo la tabla antigua (if_exists='replace')
    print("👉 Sobrescribiendo la tabla 'alumnos_produccion' en RDS...")
    df_origen.to_sql('alumnos_produccion', engine, if_exists='replace', index=False)
    
    print("\n========================================================================")
    print("✅ ¡MIGRACIÓN INICIAL COMPLETADA CON ÉXITO EN AWS RDS!")
    print(f" -> Tabla actualizada con {len(df_origen)} registros.")
    print(" -> Nueva columna 'dias_asistencia_mes' disponible en el origen relacional.")
    print("========================================================================")

if __name__ == "__main__":
    relanzar_migracion_con_asistencia()