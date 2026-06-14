import os
import psycopg2
from dotenv import load_dotenv

load_dotenv()

conn = psycopg2.connect(
    host=os.getenv('PG_HOST'),
    database=os.getenv('PG_NAME'),
    user=os.getenv('PG_USER'),
    password=os.getenv('PG_PASS'),
    port=os.getenv('PG_PORT', '5432')
)
cur = conn.cursor()

# 1. Listar todas las tablas disponibles en tu base de datos
cur.execute("""
    SELECT table_name 
    FROM information_schema.tables 
    WHERE table_schema = 'public';
""")
print("📋 Tablas encontradas en tu AWS RDS:")
for row in cur.fetchall():
    print(f" -> {row[0]}")

cur.close()
conn.close()
