// Variable global para almacenar la lista de estudiantes en memoria
let listaAlumnosGlobal = [];

document.addEventListener("DOMContentLoaded", function() {
    cargarDatos();
});

async function cargarDatos() {
    try {
        const respuesta = await fetch('/api/estudiantes_riesgo');
        const datos = await respuesta.json();

        if (datos.status === "success") {
            listaAlumnosGlobal = datos.data; // Guardamos los datos en la variable global
            procesarDashboard(datos.data);
        } else {
            console.error("Error desde el servidor:", datos.message);
        }
    } catch (error) {
        console.error("Error al conectar con la API:", error);
    }
}

function procesarDashboard(alumnos) {
    // 1. Calcular KPIs
    const total = alumnos.length;
    const criticos = alumnos.filter(a => a.nivel_riesgo === "Crítico").length;
    const medios = alumnos.filter(a => a.nivel_riesgo === "Medio").length;
    const bajos = total - criticos - medios;

    document.getElementById('kpi-total').innerText = total;
    document.getElementById('kpi-criticos').innerText = criticos;
    document.getElementById('kpi-medios').innerText = medios;

    // 2. Renderizar Gráfico (Doughnut Chart)
    const ctx = document.getElementById('graficoRiesgo').getContext('2d');
    new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: ['Riesgo Bajo', 'Riesgo Medio', 'Riesgo Crítico'],
            datasets: [{
                data: [bajos, medios, criticos],
                backgroundColor: ['#198754', '#ffc107', '#dc3545'],
                borderWidth: 0
            }]
        },
        options: {
            responsive: true,
            cutout: '70%',
            plugins: {
                legend: { position: 'bottom' }
            }
        }
    });

    // 3. Renderizar Tabla (Prioridad: Críticos y Medios)
    const tbody = document.getElementById('tabla-alumnos');
    tbody.innerHTML = ""; 

    const alumnosEnRiesgo = alumnos.filter(a => a.nivel_riesgo !== "Bajo");

    alumnosEnRiesgo.forEach(alumno => {
        const badgeColor = alumno.nivel_riesgo === 'Crítico' ? 'bg-danger' : 'bg-warning text-dark';
        
        const fila = `
            <tr>
                <td><strong>#${alumno.id_alumno}</strong></td>
                <td><span class="badge ${badgeColor}">${alumno.nivel_riesgo}</span></td>
                <td>${parseInt(alumno.total_clics)}</td>
                <td>${alumno.dias_asistencia_mes} días</td>
                <td><strong>${alumno.probabilidad_abandono}%</strong></td>
                <td>
                    <button class="btn btn-sm btn-primary shadow-sm" onclick="verDetalle(${alumno.id_alumno})">
                        🔍 Ver Ficha
                    </button>
                </td>
            </tr>
        `;
        tbody.innerHTML += fila;
    });
}

function verDetalle(idAlumno) {
    // Aquí sí que buscamos y definimos al 'alumno' de forma segura
    const alumno = listaAlumnosGlobal.find(a => a.id_alumno === idAlumno);
    
    if (!alumno) {
        console.error("No se encontró al estudiante con ID:", idAlumno);
        return;
    }

    // 1. Rellenar los campos demográficos e historial en el Modal
    document.getElementById('mod-id').innerText = `#${alumno.id_alumno}`;
    document.getElementById('mod-genero-edad').innerText = `${alumno.genero === 'M' ? 'Masculino' : 'Femenino'} | Rango ${alumno.rango_edad}`;
    document.getElementById('mod-region').innerText = alumno.region;
    document.getElementById('mod-educacion').innerText = alumno.nivel_educativo;
    document.getElementById('mod-discapacidad').innerText = alumno.discapacidad === 'Y' ? 'Sí declarado' : 'No';

    // 2. Rellenar bloques de telemetría
    document.getElementById('mod-clics').innerText = `${parseInt(alumno.total_clics)} clics`;
    document.getElementById('mod-entregas').innerText = `${parseInt(alumno.evaluaciones_entregadas)} tareas`;
    document.getElementById('mod-nota').innerText = `${parseInt(alumno.nota_media)} / 100`;
    document.getElementById('mod-asistencia').innerText = `${alumno.dias_asistencia_mes} días`;

    // 3. Configurar la barra de progreso
    const porcText = `${alumno.probabilidad_abandono}%`;
    const pElement = document.getElementById('mod-porcentaje');
    const barra = document.getElementById('mod-barra-progreso');
    
    pElement.innerText = porcText;
    barra.style.width = porcText;

    if (alumno.nivel_riesgo === 'Crítico') {
        pElement.className = "fw-bold my-1 text-danger";
        barra.className = "progress-bar bg-danger";
    } else if (alumno.nivel_riesgo === 'Medio') {
        pElement.className = "fw-bold my-1 text-warning";
        barra.className = "progress-bar bg-warning";
    } else {
        pElement.className = "fw-bold my-1 text-success";
        barra.className = "progress-bar bg-success";
    }

    // 4. Invocación por POST enviando el payload del alumno a Bedrock
    const contenedorInforme = document.getElementById('mod-informe-ia');
    contenedorInforme.innerHTML = `
        <div class="d-flex align-items-center text-primary">
            <div class="spinner-border spinner-border-sm me-2" role="status"></div>
            <span class="small">Invocando a Amazon Bedrock (Claude)...</span>
        </div>
    `;

    fetch('/api/generar_informe', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify(alumno) // Pasamos el payload del alumno completo de forma directa
    })
    .then(response => response.json())
    .then(res => {
        if (res.status === "success") {
            let textoFormateado = res.informe.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
            contenedorInforme.innerHTML = textoFormateado;
        } else {
            contenedorInforme.innerHTML = `<span class="text-danger small">⚠️ Error en Bedrock: ${res.message}</span>`;
        }
    })
    .catch(err => {
        contenedorInforme.innerHTML = `<span class="text-danger small">⚠️ Error de red al conectar con el servidor Flask.</span>`;
    });

    // 5. Levantar el Modal de Bootstrap
    const miModal = new bootstrap.Modal(document.getElementById('modalEstudiante'));
    miModal.show();
}

// =========================================================================
    // 📊 UPGRADE: DESGLOSE DE ASIGNATURAS Y CALIFICACIONES DETALLADAS
    // =========================================================================
    const tablaAsignaturas = document.getElementById('mod-tabla-asignaturas');
    tablaAsignaturas.innerHTML = ""; // Limpiamos registros anteriores

    // Buscamos todas las matrículas/registros que pertenezcan a este ID de alumno
    const registrosAlumno = listaAlumnosGlobal.filter(a => a.id_alumno === idAlumno);

    registrosAlumno.forEach(reg => {
        // Determinamos un estado visual rápido según la nota de la asignatura
        let estadoAsignatura = "";
        let colorEstado = "";
        
        if (parseInt(reg.nota_media) >= 70) {
            estadoAsignatura = "Excelente / Seguro";
            colorEstado = "text-success fw-bold";
        } else if (parseInt(reg.nota_media) >= 50) {
            estadoAsignatura = "Aprobado / Alerta";
            colorEstado = "text-warning fw-bold";
        } else {
            estadoAsignatura = "Suspenso / Crítico";
            colorEstado = "text-danger fw-bold";
        }

        // Si tu ETL renombró las columnas originales de la OULAD (code_module y code_presentation), 
        // puedes usar reg.code_module o simular nombres amigables basados en tus datos.
        // Aquí usamos placeholders descriptivos mapeados de tu JSON si existen, o valores por defecto.
        const asignaturaNombre = reg.code_module ? reg.code_module : "Módulo Académico Básico";
        const convocatoria = reg.code_presentation ? reg.code_presentation : "2026-B";

        const filaAsignatura = `
            <tr>
                <td><strong>${asignaturaNombre}</strong></td>
                <td><span class="badge bg-light text-dark border">${convocatoria}</span></td>
                <td>${reg.creditos_matriculados} ECTs</td>
                <td>${reg.intentos_previos}</td>
                <td><span class="badge bg-secondary">${parseInt(reg.evaluaciones_entregadas)} entregas</span></td>
                <td><strong class="${parseInt(reg.nota_media) < 50 ? 'text-danger' : 'text-dark'}">${parseInt(reg.nota_media)} / 100</strong></td>
                <td class="${colorEstado}">${estadoAsignatura}</td>
            </tr>
        `;
        tablaAsignaturas.innerHTML += filaAsignatura;
    });