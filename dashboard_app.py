from flask import Flask, render_template, jsonify, request
from huggingface_hub import hf_hub_download
import psycopg2
import psycopg2.extras
import pandas as pd
import joblib
import os
from dotenv import load_dotenv
import boto3
import json

load_dotenv()

# Inicializamos el cliente de AWS Bedrock Runtime
bedrock_client = boto3.client(
    service_name='bedrock-runtime',
    region_name=os.getenv('AWS_DEFAULT_REGION', 'eu-south-2')
)

app = Flask(__name__)

# 1. Cargar el modelo campeón desde Hugging Face
try:
    print("⏳ Comprobando modelo en Hugging Face...")
    ruta_modelo_cache = hf_hub_download(
        repo_id="larxmind/student-dropout-predictor-rf", 
        filename="modelo_rf_optimizado.pkl"
    )
    modelo = joblib.load(ruta_modelo_cache)
    columnas_modelo = modelo.feature_names_in_ if hasattr(modelo, 'feature_names_in_') else []
    print("✅ Modelo predictivo cargado en el servidor Flask desde la nube.")
except Exception as e:
    print(f"❌ Error al cargar el modelo: {e}")

# 2. Conexión a AWS RDS
def get_db_connection():
    conn = psycopg2.connect(
        host=os.getenv('PG_HOST'),
        database=os.getenv('PG_NAME'),
        user=os.getenv('PG_USER'),
        password=os.getenv('PG_PASS'),
        port=os.getenv('PG_PORT', '5432')
    )
    return conn

# ==============================================================================
# RUTAS DE LA APLICACIÓN WEB
# ==============================================================================

@app.route('/')
def index():
    """Sirve la interfaz principal del Dashboard (HTML)"""
    return render_template('index.html')


@app.route('/api/estudiantes_riesgo')
def api_estudiantes_riesgo():
    """Endpoint REST que el Frontend consultará para obtener predicciones en bloque"""
    try:
        conn = get_db_connection()
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        
        query = """
            SELECT 
                id_alumno, genero, region, nivel_educativo, nivel_economico, 
                rango_edad, intentos_previos, creditos_matriculados, discapacidad, 
                total_clics, evaluaciones_entregadas, nota_media, dias_asistencia_mes
            FROM alumnos_produccion 
            LIMIT 200;
        """
        cur.execute(query)
        alumnos_db = cur.fetchall()
        cur.close()
        conn.close()

        if not alumnos_db:
            return jsonify({"status": "error", "message": "No hay datos en RDS"}), 404

        df_alumnos = pd.DataFrame(alumnos_db)
        
        # Mapeos iniciales de columnas clave conocidos
        if 'genero' in df_alumnos.columns:
            df_alumnos['genero'] = df_alumnos['genero'].map({'F': 0, 'M': 1}).fillna(0).astype(int)
            
        if 'rango_edad' in df_alumnos.columns:
            df_alumnos['rango_edad'] = df_alumnos['rango_edad'].map({'0-35': 0, '35-55': 1, '55<=': 2}).fillna(0).astype(int)
            
        # Blindaje dinámico automático para strings/categorías residuales
        for col in df_alumnos.columns:
            if col == 'id_alumno':
                continue
            try:
                pd.to_numeric(df_alumnos[col])
            except Exception:
                df_alumnos[col] = df_alumnos[col].astype(str).astype('category').cat.codes
                
        df_alumnos = df_alumnos.apply(pd.to_numeric, errors='coerce').fillna(0).astype(int)

        # Rellenar columnas de contexto ausentes
        for col in columnas_modelo:
            if col not in df_alumnos.columns:
                df_alumnos[col] = 0
                
        X_pred = df_alumnos[columnas_modelo]
        probabilidades = modelo.predict_proba(X_pred)[:, 1]
        
        resultados = []
        for i, alumno in enumerate(alumnos_db):
            alumno_data = dict(alumno)
            prob = float(probabilidades[i]) * 100 
            
            if prob > 70:
                nivel_riesgo = "Crítico"
            elif prob > 40:
                nivel_riesgo = "Medio"
            else:
                nivel_riesgo = "Bajo"
                
            alumno_data['probabilidad_abandono'] = round(prob, 2)
            alumno_data['nivel_riesgo'] = nivel_riesgo
            resultados.append(alumno_data)

        resultados_ordenados = sorted(resultados, key=lambda x: x['probabilidad_abandono'], reverse=True)
        return jsonify({"status": "success", "total_analizados": len(resultados_ordenados), "data": resultados_ordenados})

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route('/api/generar_informe', methods=['POST'])
def api_generar_informe():
    """Genera un diagnóstico académico ultra-personalizado con Amazon Bedrock (Claude)

    analizando las flaquezas específicas del payload enviado por el Frontend.
    """
    try:
        alumno = request.json
        if not alumno:
            return jsonify({"status": "error", "message": "No se han recibido datos del estudiante"}), 400

        # Almacenamos métricas clave para facilitar la lectura del prompt
        clics = int(float(alumno.get('total_clics', 0)))
        entregas = int(float(alumno.get('evaluaciones_entregadas', 0)))
        nota = int(float(alumno.get('nota_media', 0)))
        asistencia = int(alumno.get('dias_asistencia_mes', 0))
        
        # Contexto del curso: asumimos un estándar de 3 tareas obligatorias en los primeros 45 días
        tareas_totales_periodo = 3
        
        # Redactamos el Prompt de Ingeniería enfocado en Analítica de IA Explicable (XAI)
        prompt_data = f"""
        Actúa como un Auditor Académico y experto en Retención de Alumnos mediante Inteligencia Artificial.
        Un modelo de Gradient Boosting ha determinado que el estudiante #{alumno['id_alumno']} tiene una probabilidad de abandono del {alumno['probabilidad_abandono']}%.
        
        Analiza de forma única su telemetría e interacciones de los primeros 45 días de curso para justificar este riesgo:
        - Interacción digital: {clics} clics registrados en el Aula Virtual.
        - Entregas académicas: Ha entregado {entregas} de un total de {tareas_totales_periodo} tareas programadas para este periodo.
        - Rendimiento: Nota media actual de {nota}/100 en las tareas entregadas.
        - Asistencia física: Ha acudido {asistencia} días al aula presencial este mes.
        
        Datos de entorno sociodemográfico:
        - Región geográfica: {alumno['region']}
        - Nivel de estudios previo: {alumno['nivel_educativo']}
        - Percentil económico del área: {alumno['nivel_economico']}
        - Discapacidad declarada: {alumno['discapacidad']}
        
        INSTRUCCIONES DE REDACCIÓN:
        Escribe un informe de diagnóstico clínico personalizado (máximo 4 líneas). Evita plantillas genéricas. 
        Detecta la anomalía específica combinando las variables. Por ejemplo:
        1. Si la asistencia es alta pero la nota es baja, indica que hay un problema de "comprensión conceptual o ritmo", no de absentismo o desconexión.
        2. Si los clics y tareas son 0, destaca "inactividad y abandono temprano desatendido".
        3. Si la nota es buena pero tiene pocas entregas sobre el total de {tareas_totales_periodo}, destaca "riesgo por desatención de plazos o entregas incompletas".
        
        Concluye siempre con una acción de intervención directa, humana y aplicable para el tutor académico.
        """

        body = json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 300,
            "temperature": 0.2, # Temperatura baja para garantizar objetividad clínica
            "messages": [
                {
                    "role": "user",
                    "content": prompt_data
                }
            ]
        })


        response = bedrock_client.invoke_model(
            body=body,
            modelId= 'eu.anthropic.claude-haiku-4-5-20251001-v1:0',
            accept='application/json',
            contentType='application/json'
        )

        response_body = json.loads(response.get('body').read())
        text_informe = response_body['content'][0]['text'].strip()

        return jsonify({
            "status": "success",
            "informe": text_informe
        })

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500
    

if __name__ == '__main__':
    app.run(debug=True, port=5000)