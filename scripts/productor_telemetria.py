import os
import json
import time
import pandas as pd
from kafka import KafkaProducer
from dotenv import load_dotenv

load_dotenv()

print("=== INICIANDO SERVIDOR DE TELEMETRÍA (PRODUCTOR KAFKA LOCAL) ===")

# Conexión directa a nuestro Kafka en Docker sin contraseñas (entorno local seguro)
try:
    productor = KafkaProducer(
        bootstrap_servers=os.getenv('KAFKA_BROKER'),
        value_serializer=lambda v: json.dumps(v).encode('utf-8')
    )
    print("  -> Conexión exitosa al clúster de Kafka en Docker (localhost:9092).")
except Exception as e:
    print(f"  -> ERROR de conexión a Kafka: {e}")
    exit(1)

TOPIC = 'telemetria_frontend'

# Cargar logs reales del OULAD
print("  -> Cargando logs históricos del sistema (studentVle.csv)...")
try:
    df_logs = pd.read_csv('datos_brutos/studentVle.csv', nrows=5000)
    df_logs = df_logs.rename(columns={
        'id_student': 'id_alumno',
        'id_site': 'id_recurso',
        'date': 'dia_del_curso',
        
        'sum_click': 'numero_clics'
    })

    df_logs = df_logs[df_logs['dia_del_curso'] <= 45]

    
    eventos = df_logs[['id_alumno', 'id_recurso', 'dia_del_curso', 'numero_clics']].to_dict(orient='records')
    print(f"  -> {len(eventos)} eventos listos para ser emitidos.")
except FileNotFoundError:
    print("  -> ERROR: No se encuentra 'studentVle.csv' en 'datos_brutos'.")
    exit(1)

print("\n[EMITIENDO EVENTOS EN TIEMPO REAL - Pulsa Ctrl+C para detener]")
try:
    for evento in eventos:
        evento['timestamp_evento'] = time.time()
        productor.send(TOPIC, value=evento)
        print(f"Enviado -> Alumno {evento['id_alumno']} hizo {evento['numero_clics']} clics.")
        time.sleep(0.5)
except KeyboardInterrupt:
    print("\n  -> Simulación detenida manualmente.")
finally:
    productor.flush()
    productor.close()
    print("=== PRODUCTOR KAFKA DESCONECTADO ===")