# ViZDoom: Defend the Line

Proyecto de aprendizaje por refuerzo para resolver `VizdoomDefendLine-v1`
mediante agentes visuales. Este README documenta el MDP, cómo reproducir los
experimentos y el estado de los requisitos de la asignatura.

## Formulación del MDP

- **Entorno y transiciones:** `VizdoomDefendLine-v1`, mediante Gymnasium y
  ViZDoom. El entorno determina las transiciones `P(s' | s, a)`.
- **Estado:** cuatro fotogramas recientes en escala de grises, redimensionados
  a 84 × 84 y apilados; forma `(4, 84, 84)`, tipo `uint8`.
- **Acciones:** espacio discreto de combinaciones de botones que ofrece el
  entorno (`max_buttons_pressed=3`). El agente elige el índice de una
  combinación.
- **Recompensa:** recompensa original del escenario, sin reward shaping.
- **Descuento:** `gamma=0.99` en la configuración DQN actual.
- **Fin del episodio:** `terminated` indica un final propio del escenario
  (por ejemplo, la muerte del jugador); `truncated` indica que se alcanzó el
  límite de tiempo del entorno. DQN enmascara el bootstrap solo para
  `terminated`, pero reinicia el episodio tanto para `terminated` como para
  `truncated`.

ViZDoom Defend the Line usa una API compatible con Gymnasium y no es uno de los
entornos de laboratorio excluidos por la propuesta (CliffWalking o Taxi).

## Estado frente a la rúbrica

Estado revisado el 17 de diciembre de 2026.

| Requisito | Estado actual |
|---|---|
| Formular el problema como MDP | Completado. En `VizdoomDefendLine-v1` (`defend_the_line.cfg`) no hay condición binaria de éxito (+1 por baja, `death_penalty = 1` al morir hasta agotar la salud); la tasa de éxito se declara no aplicable. |
| Baseline aleatorio | Completado y evaluado en 50 episodios (`7,72 ± 3,67`, seeds de entorno `200`–`249`). |
| Dos métodos principales, programados por el estudiante | Completado. DQN y Dueling DQN implementados en PyTorch desde cero; además se incluyen PPO y Rainbow con Ray RLlib como ampliación comparativa y el baseline aleatorio como referencia. |
| Barrido de hiperparámetros | Completado. Barridos `learning_rate × gamma` (DQN/Dueling en `results/sweeps/` y PPO/Rainbow en `results/rllib_sweeps/`), barrido ortogonal $L_9$ de arquitectura CNN (`results/cnn_sweeps/`) y sensibilidad del soporte C51 para Rainbow. |
| Evaluación separada | Completado. Comparación final de los 4 modelos (3 seeds × 50.000 pasos) evaluados en modo greedy (`epsilon=0`) durante 50 episodios (`200`–`249`) en `results/final_comparisons/`. |
| Figuras y métricas obligatorias | Completado. Generadas las curvas de aprendizaje, mapas de calor, tabla final (`final_metrics_table.md`), análisis retrospectivo de eficiencia de muestras (`sample_efficiency_posthoc.csv`) y figuras estáticas PNG/PDF en `results/figures/` (`scripts.export_report_figures`). |
| Reproducibilidad | Completado. Configuraciones YAML, parámetros JSON, resultados CSV, rutas portables y dependencias exactas en `requirements.txt` y `requirements-rllib.txt`. |
| Código y resultados en el repositorio | Completado. `.gitignore` excluye entornos virtuales, ejecuciones preliminares y checkpoints pesados de RLlib, conservando CSV/JSON/HTML y los modelos finales `.pt` (`dqn_seed*.pt` de 2 MB y `dueling_seed*.pt` de ~50 MB). |
| Memoria, exposición y declaración de IA | Completado. Memoria en PDF (`memoria/memoria.pdf`, con portada, enlace al repositorio y declaración de uso de IA) y material de exposición en `presentacion/` (diapositivas PDF, guion, GIFs de ejecución y visualizaciones de convoluciones). |

## Estructura del repositorio y resultados finales

```text
vizdoom-defend-the-line/
├── configs/                  # Configuraciones YAML de barridos y comparación final
├── memoria/                  # Memoria en LaTeX y PDF final (memoria/memoria.pdf)
├── presentacion/             # Diapositivas PDF, guion, GIFs de gameplay y mapas CNN
├── src/                      # Entorno Gymnasium, redes CNN, replay buffer y agentes
├── scripts/                  # Entrenamiento, evaluación, barridos, figuras y grabación
├── tests/                    # Suite de tests unitarios
└── results/
    ├── sweeps/sweep_20261208_221422_788661/                        # Barrido LR × gamma (DQN y Dueling)
    ├── rllib_sweeps/rllib_sweep_20261210_201333_776508/            # Barrido LR × gamma (PPO y Rainbow)
    ├── rllib_sweeps/rainbow_support_sweep_20261212_234738_579329/  # Soporte C51 (Rainbow)
    ├── cnn_sweeps/cnn_architecture_sweep_20261213_022542_853283/   # Barrido arquitectura CNN (L9)
    ├── final_comparisons/final_comparison_20261213_224301_579769/  # Comparación final (4 modelos + baseline)
    └── figures/                                                    # Figuras estáticas PNG/PDF para la memoria
```

Las ejecuciones preliminares (`results/runs/`, `results/final_runs/`,
`results/evaluations/` y los checkpoints antiguos de `results/models/`) y los
checkpoints pesados de RLlib (`> 50–100 MB`) quedan excluidos en `.gitignore`
para mantener el repositorio limpio y ligero.

Para regenerar las figuras estáticas (PNG a 300 DPI y PDF vectorial en español)
a partir de los CSV finales sin volver a entrenar:

```powershell
python -m scripts.export_report_figures
```

Para grabar GIFs de ejecución o exportar las etapas de preprocesado y
activaciones convolucionales usadas en la presentación:

```powershell
python -m scripts.record_gameplay --algo dueling --model results\final_comparisons\final_comparison_20261213_224301_579769\checkpoints\dueling_seed2.pt --output presentacion\dueling_dqn_gameplay.gif
python -m scripts.export_convolution_frames --model results\final_comparisons\final_comparison_20261213_224301_579769\checkpoints\dueling_seed2.pt --output-dir presentacion\frames_convolucion
```

El requisito mínimo es comparar dos métodos propios y el baseline. Stable-Baselines3
no se debe usar para esos dos métodos; se permite como comprobación adicional o
referencia. Dueling DQN mantiene el mismo entrenamiento DQN y reemplaza la cabeza
de salida por ramas de valor `V(s)` y ventaja `A(s,a)`, combinadas como
`Q(s,a) = V(s) + A(s,a) - mean_a(A(s,a))`. La arquitectura se basa en Wang et
al., “Dueling Network Architectures for Deep Reinforcement Learning” (ICML 2016).

## Instalación reproducible

Se recomienda Python 3.11.9. Las versiones fijadas corresponden al entorno
validado en Windows con una NVIDIA GTX 1060 de 6 GB y CUDA disponible. Desde esta
carpeta:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu126 -r requirements.txt
```

Si la máquina no tiene GPU, PyTorch puede ejecutarse en CPU, aunque el
entrenamiento visual será más lento. Indica el hardware y el tiempo real de cada
experimento en los resultados y en la memoria.

## Ejecutar y evaluar

Ejecuta estos comandos desde la carpeta del proyecto.

Baseline aleatorio:

```powershell
python -m scripts.evaluate --episodes 10 --seed 0
```

Entrenamiento DQN (política epsilon-greedy, replay buffer y red objetivo):

```powershell
python -m scripts.train --steps 50000 --seed 0 --save-path results/models/dqn_seed0.pt
```

Entrenamiento Dueling DQN, con el mismo bucle de entrenamiento y una arquitectura
de dos ramas:

```powershell
python -m scripts.train --algorithm dueling --steps 50000 --seed 0 --save-path results/models/dueling_seed0.pt
```

Los pasos de interacción y la configuración deben mantenerse iguales al
comparar métodos. Cada corrida guarda el modelo `.pt`, las métricas por episodio
en CSV y sus parámetros en JSON dentro de `results/`.

Evaluación separada, sin exploración ni actualización de pesos, con las mismas
semillas para ambos agentes:

```powershell
python -m scripts.evaluate --episodes 50 --seed 100
python -m scripts.evaluate --model results/models/dqn_seed0.pt --episodes 50 --seed 100
python -m scripts.evaluate --model results/models/dueling_seed0.pt --episodes 50 --seed 100
```

Para ver jugar el checkpoint después del entrenamiento:

```powershell
python -m scripts.evaluate --model results/models/dqn_seed0.pt --episodes 3 --seed 0 --render --render-delay 0.1
```

El entrenamiento genera un HTML interactivo de las curvas DQN y Dueling DQN.
También se puede regenerar con:

```powershell
python -m scripts.plot_results_html
```

## Barrido de hiperparámetros

El barrido configurado compara DQN y Dueling DQN en 25 combinaciones de
`learning_rate` y `gamma`, con las semillas 0, 1 y 2 y 10.000 pasos por corrida:

| Elemento | Protocolo |
|---|---|
| Algoritmos | DQN y Dueling DQN |
| `learning_rate` | `0.00001`, `0.00005`, `0.0001`, `0.0005`, `0.001` |
| `gamma` | `0.90`, `0.95`, `0.99`, `0.995`, `0.999` |
| Semillas de entrenamiento | `0`, `1`, `2` para cada configuración |
| Presupuesto | `10.000` pasos por corrida |
| Métrica para el filtro inicial | Media del retorno de los últimos 10 episodios completos de cada corrida; agregada entre las 3 semillas |
| Parámetros fijos | Adam, buffer `5000`, batch `128`, inicio de aprendizaje `1000`, sincronización target cada `1000` pasos, epsilon inicial `1.0`, mínimo `0.05` y decaimiento en `40000` pasos |
| Total | `2 × 5 × 5 × 3 = 150` corridas; `1.500.000` pasos de interacción |

El filtro usa retorno durante entrenamiento, por lo que sirve para seleccionar
configuraciones candidatas, no para afirmar cuál agente gana. Las candidatas se
deben volver a entrenar con el presupuesto final y comparar con evaluación
greedy separada, usando las mismas semillas y episodios para ambos algoritmos.

```powershell
python -m scripts.sweep --dry-run
python -m scripts.sweep
```

Si se interrumpe, se puede reanudar en la carpeta existente. Por ejemplo:

```powershell
python -m scripts.sweep --resume results/sweeps/sweep_20261208_221422_788661
```

La reanudación valida que `config.yaml` coincida y omite las corridas que ya
figuran como completas en `sweep_runs.csv`. La corrida interrumpida se vuelve a
entrenar desde cero porque no se guardan sus pesos ni su replay buffer; sus CSV
parciales se conservan como registro, pero no cuentan como corrida terminada.

La configuración está en `configs/sweep.yaml`. El barrido completo ejecuta 150
corridas (1.500.000 pasos de interacción en total). Guarda resultados por
corrida, agregados por combinación y un mapa de calor HTML dentro de
`results/sweeps/`, además de una gráfica HTML que compara las curvas de las
mejores configuraciones de DQN y Dueling DQN. Ambos informes se generan desde
`scripts/sweep.py`. Para regenerarlos desde un barrido completo, sin entrenar:

```powershell
python -m scripts.sweep --report-only results/sweeps/<sweep-id>
```

No guarda checkpoints de cada corrida; entrena
después las configuraciones seleccionadas con el presupuesto final.
Cada JSON de corrida registra el tiempo real de entrenamiento; usa esos valores
para informar el coste experimental, no una estimación previa.

El informe actual es útil para inspeccionar el entrenamiento, pero no sustituye
las figuras comparativas exigidas. La evaluación imprime sus estadísticas; sus
resultados por episodio todavía deben guardarse en CSV/JSON para reproducir el
análisis.

## Diseño experimental exigido

1. Entrenar los dos métodos principales y el baseline con el mismo presupuesto,
   semillas y condiciones de evaluación.
2. Ejecutar varias semillas. Informar el retorno greedy como media ± desviación
   típica de varios episodios.
3. Ejecutar el barrido de `configs/sweep.yaml`, elegir la configuración según
   los resultados y justificarla; luego entrenar las configuraciones elegidas
   con el presupuesto final.
4. Fijar y declarar antes de los experimentos el criterio de parada y el
   umbral de retorno usado para medir eficiencia de muestras.
5. Incluir retorno de evaluación, tasa de éxito si el entorno la define,
   eficiencia de muestras y coste de entrenamiento (tiempo y hardware).
6. Preparar las figuras obligatorias: curvas de aprendizaje de los dos métodos
   y baseline en una misma figura; curva o mapa del barrido; tabla final con las
   métricas. Los ejes deben tener unidades y las leyendas deben indicar método
   y número de semillas.
7. Fijar las semillas del entorno, NumPy y PyTorch, y guardar en YAML la
   configuración de cada experimento en vez de depender solo de valores
   escritos en los scripts.

El barrido está implementado; falta interpretar y justificar sus resultados,
guardar las evaluaciones finales en bruto y generar las comparaciones de
resultados.
Rainbow, reward shaping, ablations y una comparación con SB3 son ampliaciones,
no sustituyen los requisitos mínimos.

Como extensiones opcionales, se añadieron configuraciones de **PPO** y
**Rainbow** con Ray RLlib. No reemplazan DQN ni Dueling DQN, y todavía requieren
instalación y ejecución separadas para validar sus resultados.

### Barrido de arquitectura CNN en los cuatro modelos

El barrido de `configs/cnn_architecture_sweep.yaml` compara nueve arquitecturas
equilibradas por modelo (DQN, Dueling, PPO y Rainbow), con tres seeds, 10.000
pasos y diez episodios greedy de evaluación por corrida. Incluye profundidad
(2/3/4 capas convolucionales), multiplicador de canales (0,5×/1×/2×), perfil
kernel/stride y tamaño de la cabeza fully connected (256/512/1024). El diseño
L9 incluye la CNN actual como referencia y permite visualizar heatmaps de cada
par de factores; no es una búsqueda exhaustiva de las 81 combinaciones.

Ejecuta ambos comandos desde la carpeta del proyecto y usa el entorno RLlib,
que contiene las dependencias de los cuatro modelos:

```powershell
.\.venv-rllib\Scripts\python.exe -m scripts.sweep_cnn_architectures --dry-run
.\.venv-rllib\Scripts\python.exe -m scripts.sweep_cnn_architectures
```

El cribado ejecuta 108 entrenamientos (1.080.000 pasos) y 1.080 episodios
greedy. El directorio de resultados incluye los CSV y un heatmap HTML para cada
algoritmo. Para continuar una ejecución interrumpida:

```powershell
.\.venv-rllib\Scripts\python.exe -m scripts.sweep_cnn_architectures --resume results/cnn_sweeps/<sweep-id>
```

### Comparación final de los cuatro modelos

La comparación final usa la mejor CNN observada para cada algoritmo y los
hiperparámetros seleccionados en los barridos previos. Entrena cada modelo con
50.000 pasos y las seeds `0`, `1` y `2`; evalúa cada checkpoint de forma greedy
durante 50 episodios con las mismas seeds de evaluación `200`–`249`. Son 12
entrenamientos y 600 episodios de evaluación de agentes. También mide el
baseline aleatorio en esos mismos 50 episodios/seeds de entorno; este no se
entrena.

Primero valida el presupuesto y las configuraciones:

```powershell
.\.venv-rllib\Scripts\python.exe -m scripts.run_final_comparison --dry-run
```

Cuando estés listo, inicia el experimento:

```powershell
.\.venv-rllib\Scripts\python.exe -m scripts.run_final_comparison
```

Si se interrumpe, reanuda con la carpeta que indique la consola:

```powershell
.\.venv-rllib\Scripts\python.exe -m scripts.run_final_comparison --resume results/final_comparisons/<comparison-id>
```

Al finalizar se guardan `final_comparison.html`, `comparison_summary.csv` y
`comparison_runs.csv` en la carpeta de la comparación. Los ganadores del
barrido CNN son candidatos preliminares seleccionados con 10 episodios; esta
evaluación confirmatoria independiente es la que se debe usar para la
comparación final. El HTML y la tabla muestran los cuatro modelos y el baseline
aleatorio.

Para generar las dos curvas de aprendizaje con los datos finales ya guardados
(sin volver a entrenar), ejecuta:

```powershell
.\.venv-rllib\Scripts\python.exe -m scripts.plot_final_learning_curves
```

El script detecta la comparación completa más reciente y escribe
`learning_curves_dqn_dueling_random.html`,
`learning_curves_all_models_random.html` y `learning_curve_points.csv` en esa
carpeta. Ambas figuras usan pasos de entorno en el eje X, media entre tres
semillas y una banda de ±1 desviación típica entre seeds. DQN/Dueling se
suavizan sobre 20 episodios; PPO/Rainbow, sobre cinco iteraciones RLlib. La
línea Random es una referencia fija calculada de su evaluación de 50 episodios,
no una curva de aprendizaje. Las curvas de entrenamiento incluyen la política
de recopilación de datos (epsilon-greedy en DQN/Dueling); no son puntuaciones
greedy finales ni estimadores idénticos entre implementaciones.

Se puede calcular, de forma **retrospectiva**, cuántos pasos tardó cada seed
en mantener un retorno medio de al menos 15 durante dos bloques consecutivos
de 5.000 pasos:

```powershell
.\.venv-rllib\Scripts\python.exe -m scripts.analyze_sample_efficiency --threshold 15 --bin-size 5000 --consecutive-bins 2
```

El resumen por seed se guarda en `sample_efficiency_posthoc.csv`. Como este
umbral no se fijó antes de los entrenamientos, debe describirse como análisis
exploratorio, no como criterio preregistrado. La tabla final está en
`final_metrics_table.md`.

### Ejecutar extensiones con Ray RLlib

Ray RLlib 2.61.0 fija Gymnasium 1.2.2, mientras que el entorno principal usa
Gymnasium 1.4.0. Para no alterar el entorno del proyecto —ni una ejecución DQN
activa— instala RLlib en un entorno virtual separado:

```powershell
py -3.11 -m venv .venv-rllib
.\.venv-rllib\Scripts\Activate.ps1
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu126 -r requirements-rllib.txt
```

La configuración PPO está en `configs/ppo.yaml`; Rainbow en
`configs/rainbow.yaml`. Rainbow activa Double DQN, replay priorizado, Dueling,
n-step, NoisyNet y aprendizaje C51 (51 átomos). El preprocesamiento adapta las
observaciones apiladas a canales al final, como espera el CNN de RLlib.
El soporte C51 inicial `[-100, 100]` es provisional: contrástalo con los
retornos observados antes de tratar esos resultados como definitivos.

RLlib asigna la GTX al learner y deja la simulación de ViZDoom en CPU. El
entrenamiento falla explícitamente si PyTorch no detecta CUDA o Ray no dispone
de una GPU. Las configuraciones finalistas del barrido de 10.000 pasos,
preparadas para entrenar 50.000 pasos, están en
`configs/ppo_final_tuned_50k.yaml` y `configs/rainbow_final_tuned_50k.yaml`.
Las corridas se agrupan bajo `results/rllib_runs/final_tuned_50k_20261212/`.
Cada subcarpeta de corrida incluye algoritmo, fecha y semilla, con checkpoints
y métricas separados del barrido.

```powershell
.\.venv-rllib\Scripts\python.exe -m scripts.train_rllib --algorithm ppo --config configs\ppo_final_tuned_50k.yaml --dry-run
.\.venv-rllib\Scripts\python.exe -m scripts.train_rllib --algorithm rainbow --config configs\rainbow_final_tuned_50k.yaml --dry-run
```

Entrena las tres semillas para una comparación equivalente con DQN/Dueling:

```powershell
foreach ($seed in 0..2) {
    .\.venv-rllib\Scripts\python.exe -m scripts.train_rllib --algorithm ppo --config configs\ppo_final_tuned_50k.yaml --seed $seed --output-dir results\rllib_runs\final_tuned_50k_20261212
    if ($LASTEXITCODE -ne 0) { break }
}
foreach ($seed in 0..2) {
    .\.venv-rllib\Scripts\python.exe -m scripts.train_rllib --algorithm rainbow --config configs\rainbow_final_tuned_50k.yaml --seed $seed --output-dir results\rllib_runs\final_tuned_50k_20261212
    if ($LASTEXITCODE -ne 0) { break }
}
```

Cada corrida anuncia `Training learner on GPU: ...`; dispositivo y modelo de GPU
también quedan guardados en `metadata.json`. Los checkpoints y métricas se
guardan dentro de los directorios indicados. Evalúa cada checkpoint con 50
episodios greedy y la misma semilla de evaluación:

Genera el informe de progreso usando los CSV ya guardados (no ejecuta el
entorno):

```powershell
.\.venv-rllib\Scripts\python.exe -m scripts.plot_rllib_training_results
```

El HTML queda en
`results/rllib_runs/final_tuned_50k_20261212/rllib_training_results.html`.
Incluye retorno medio, longitud de episodio y tiempo por iteración; RLlib no
guarda los gráficos DQN específicos de pérdida y epsilon.

```powershell
.\.venv-rllib\Scripts\python.exe -m scripts.evaluate_rllib --model results\rllib_runs\final_tuned_50k_20261212\<run-id>\checkpoint --episodes 50 --seed 100
```

Para la comparación previa de PPO y Rainbow, guarda los registros por checkpoint,
los CSV de evaluación y los resúmenes JSON bajo
`results/evaluations/final_tuned_50k_20261212/`, manteniendo la estructura de la
evaluación anterior. Una vez evaluados los seis checkpoints, genera la
comparación en HTML y CSV (incluye evaluación greedy y curvas de entrenamiento):

```powershell
.\.venv-rllib\Scripts\python.exe -m scripts.plot_rllib_evaluation_results --results-dir results\evaluations\final_tuned_50k_20261212
```

El informe se guarda en
`results/evaluations/final_tuned_50k_20261212/evaluation_comparison.html`.

### Barrido PPO y Rainbow

`scripts/sweep_rllib.py` aplica el mismo protocolo de búsqueda que el barrido
DQN/Dueling: 5 valores de `learning_rate` × 5 de `gamma`, 3 semillas y 10.000
pasos por corrida. Son 25 combinaciones por algoritmo, 150 corridas y 1.500.000
pasos en total. El criterio de selección es la media de hasta las últimas 10
iteraciones de entrenamiento que reportaron `episode_return_mean`; sirve para
seleccionar candidatas, no sustituye la evaluación greedy final.

La búsqueda usa `configs/ppo.yaml` y `configs/rainbow.yaml` como bases. Se puede
previsualizar sin Ray ni entrenamiento y ejecutarse desde el entorno aislado:

```powershell
.\.venv-rllib\Scripts\python.exe -m scripts.sweep_rllib --dry-run
.\.venv-rllib\Scripts\python.exe -m scripts.sweep_rllib
```

Los resultados, la configuración base congelada, el CSV agregado y el mapa de
calor quedan en `results/rllib_sweeps/<sweep-id>/`. Para continuar un barrido
interrumpido:

```powershell
.\.venv-rllib\Scripts\python.exe -m scripts.sweep_rllib --resume results/rllib_sweeps/<sweep-id>
```

El barrido no guarda checkpoints por combinación; guarda las métricas y
configuraciones de cada corrida para reducir el espacio usado. Al terminar,
reentrena las configuraciones candidatas seleccionadas y evalúalas por separado.

Para probar por separado el soporte C51 de Rainbow, se comparan tres rangos con
el resto de la configuración final fija: el actual `[-100, 100]`, `[-50, 50]`
y `[-25, 50]`. Son 3 rangos × 3 seeds × 10.000 pasos (90.000 pasos en total).
Primero se puede validar el presupuesto sin iniciar entrenamiento:

```powershell
.\.venv-rllib\Scripts\python.exe -m scripts.sweep_rainbow_support --dry-run
.\.venv-rllib\Scripts\python.exe -m scripts.sweep_rainbow_support
```

Los resultados por seed, el resumen y el HTML comparativo quedan agrupados en
`results/rllib_sweeps/rainbow_support_sweep_<timestamp>/`.

## Entrega académica

- Repositorio público de GitHub, con instrucciones que permitan clonar,
  instalar y reproducir los experimentos en un entorno limpio.
- `requirements.txt` con versiones exactas; resultados brutos CSV/JSON y
  checkpoints de menos de 50 MB que se usen en la memoria.
- Memoria de un máximo de 6–10 páginas (sin portada, referencias ni anexos):
  introducción, MDP, métodos, diseño experimental, resultados, discusión y
  limitaciones, conclusiones, declaración de IA y referencias.
- Exposición oral de 5–10 minutos y unos 5 minutos de preguntas; preparar una
  demostración o vídeo del agente y poder explicar el código, hiperparámetros y
  resultados.
- Declarar en la memoria qué herramientas de IA se usaron, para qué y qué se
  verificó personalmente; el estudiante debe poder defender todo el trabajo.
- El trabajo es individual, representa el 40 % de la nota de la asignatura y
  requiere al menos un 5. El reparto indicado es memoria 40 %, código 20 % y
  exposición 40 %.

Fechas indicadas en la propuesta: tema, 20 de noviembre de 2026 (recomendado);
memoria y repositorio, 18 de diciembre de 2026; exposición, 22 de diciembre de
2026.
