import json
import boto3
import os
from dotenv import load_dotenv

def generar_prompt_tutor(payload_alumno):
    """
    Construye el System Prompt y el User Prompt inyectando los datos del alumno.
    """
    system_prompt = """Eres un Asistente de Orientación Académica experto en retención escolar.
Tu objetivo es analizar los datos predictivos de estudiantes en riesgo de abandono escolar (Churn) y redactar un informe ejecutivo para el Tutor del alumno.

REGLAS ESTRICTAS:
1. No te dirijas al alumno, dirígete al Tutor Escolar.
2. Sé objetivo, profesional y empático.
3. Basa tus recomendaciones ÚNICAMENTE en los datos matemáticos y demográficos proporcionados. No inventes causas.
4. Tu respuesta debe tener tres partes:
   - Análisis de Situación: Resumen rápido de por qué ha saltado la alerta.
   - Contexto del Alumno: Cómo su perfil demográfico o historial puede estar afectando.
   - Plan de Acción Propuesto: 2 o 3 acciones concretas que el tutor debería tomar hoy.
   - Borrador de Email: Un texto sugerido y empático que el tutor pueda copiar, pegar y enviar al alumno."""

    user_prompt = f"""Por favor, genera el informe de alerta temprana para el siguiente estudiante:
    
DATOS DEL SISTEMA PREDICTIVO:
{json.dumps(payload_alumno, indent=2, ensure_ascii=False)}
"""
    return system_prompt, user_prompt

def invocar_agente_aws(payload_alumno):
    """
    Se conecta a Amazon Bedrock e invoca a Claude 3 Haiku para generar el informe.
    """
    load_dotenv()
    system, user = generar_prompt_tutor(payload_alumno)
    
    print("========================================================================")
    print("🚀 CONECTANDO CON AWS BEDROCK (CLAUDE 3 HAIKU)...")
    print("========================================================================")
    
    try:
        # Iniciamos el cliente de AWS Bedrock
        client = boto3.client('bedrock-runtime')
        
        # ID del modelo de Anthropic en AWS
        model_id = 'anthropic.claude-3-haiku-20240307-v1:0'
        
        # Formato específico requerido por la API de Claude 3
        body = json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 1500,
            "system": system,
            "messages": [
                {
                    "role": "user",
                    "content": user
                }
            ],
            "temperature": 0.3 # Baja temperatura = respuestas más lógicas y menos creativas/alucinadas
        })

        response = client.invoke_model(
            body=body,
            modelId=model_id,
            accept='application/json',
            contentType='application/json'
        )
        
        # Decodificamos la respuesta
        response_body = json.loads(response.get('body').read())
        texto_generado = response_body.get('content')[0].get('text')
        
        print("\n📥 INFORME RECIBIDO:")
        print("-" * 72)
        print(texto_generado)
        print("-" * 72)
        
        return texto_generado

    except Exception as e:
        print(f"\n❌ Error al conectar con AWS Bedrock: {e}")
        print("Asegúrate de tener habilitado el acceso al modelo Claude 3 Haiku en la consola de AWS.")
        return None

if __name__ == "__main__":
    from explicabilidad_shap import obtener_explicacion_alumno
    
    print("1. Analizando alumno con Motor SHAP...")
    payload = obtener_explicacion_alumno(
        id_alumno=30268, 
        ruta_modelo='datos_procesados/modelo_rf_optimizado.pkl',
        ruta_datos_ml='datos_procesados/dataset_preparado_ml.csv',
        ruta_datos_maestro='datos_procesados/dataset_maestro_churn.csv'
    )
    
    if "error" in payload:
        print(payload["error"])
    elif not payload.get("alerta", False):
        print(payload["mensaje"])
    else:
        print("2. Motor completado. Pasando contexto a IA Generativa...")
        invocar_agente_aws(payload)