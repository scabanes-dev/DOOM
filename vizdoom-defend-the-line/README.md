# ViZDoom: Defend the Line

Proyecto de aprendizaje por refuerzo para entrenar agentes visuales en
`VizdoomDefendLine-v1`, usando la interfaz Gymnasium de ViZDoom.

## Alcance inicial

- Observaciones: imagen en escala de grises, redimensionada a 84 × 84 y con
  los últimos cuatro fotogramas apilados.
- Frame skip: 4 fotogramas por acción.
- Acciones: el entorno ofrece combinaciones de botones, de modo que el agente
  puede girar y disparar simultáneamente.
- Recompensa: recompensa original del escenario, sin shaping.
- Baseline inicial: política aleatoria.

En Gymnasium, la muerte termina el episodio (`terminated`) y el límite de
tiempo lo trunca (`truncated`). Conviene mantener esa distinción al entrenar
DQN, porque afecta al cálculo del valor futuro.

## Instalación

Se recomienda Python 3.10 o 3.11 en Windows. Desde esta carpeta, crea y activa
un entorno virtual e instala las dependencias:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

En PowerShell, si la política de ejecución impide activar el entorno, puedes
invocar directamente `.\.venv\Scripts\python.exe` en los comandos siguientes.

## Ejecutar el baseline aleatorio

```powershell
python -m scripts.evaluate --episodes 10 --seed 0
```

Para ver el juego mientras se evalúa:

```powershell
python -m scripts.evaluate --episodes 3 --render
```

La evaluación imprime retorno y duración por episodio, además de la media y
desviación típica. Es una comprobación inicial del entorno, no un resultado
experimental; para comparar agentes, usa varias semillas y el mismo número de
episodios de evaluación.

## Siguientes pasos

1. Verificar que el entorno y el baseline funcionan en el equipo de trabajo.
2. Entrenar DQN con replay buffer y una CNN pequeña; registrar retornos y
   duración por episodio.
3. Comparar DQN con Dueling DQN manteniendo iguales las semillas y el
   presupuesto de interacción.
4. Añadir componentes de Rainbow incrementalmente y documentar cada cambio.
5. Probar reward shaping como experimento separado, conservando la recompensa
   original como referencia.

La simulación de ViZDoom y el preprocesado también consumen CPU y memoria. La
GTX 1060 puede acelerar el entrenamiento de la red, pero conviene empezar con
un replay buffer moderado y comprobar la disponibilidad de CUDA antes de
planificar experimentos largos. El baseline aleatorio no requiere GPU.
