# Tabla final de resultados

Evaluación greedy de 50 episodios por checkpoint, con seeds de entorno 200–249.
Los agentes se entrenaron durante 50.000 pasos con tres seeds de entrenamiento
(0, 1 y 2). El baseline aleatorio se evaluó en los mismos 50 episodios, pero no
se entrena.

| Método | Retorno medio ± DE entre seeds | DE media entre episodios | Tiempo medio de entrenamiento ± DE (min) | `learning_rate` | `gamma` | CNN (canales, kernel, stride); cabeza |
|---|---:|---:|---:|---:|---:|---|
| DQN | 14,59 ± 3,81 | 4,87 | 52,0 ± 21,7 | 0,00005 | 0,99 | `[(32,8,4),(64,3,2),(64,3,1),(64,3,1)]`; 256 |
| Dueling DQN | 21,46 ± 0,68 | 5,10 | 79,7 ± 1,5 | 0,00005 | 0,90 | `[(64,8,4),(128,3,2),(128,3,1)]`; 1024 |
| PPO | 21,45 ± 0,24 | 4,79 | 44,1 ± 1,1 | 0,0005 | 0,90 | `[(32,6,3),(64,4,2)]`; 1024 |
| Rainbow | 11,62 ± 1,60 | 3,50 | 135,2 ± 25,4 | 0,00005 | 0,999 | `[(64,8,4),(128,3,2),(128,3,1)]`; 1024 |
| Random baseline | 7,72 | 3,67 | — | — | — | Sin red neuronal |

## Eficiencia de muestras (análisis retrospectivo)

Se considera alcanzado el umbral cuando la media de retorno de dos bloques
consecutivos de 5.000 pasos es ≥15. Se informa el final del segundo bloque que
cumple el criterio. **Este umbral no se predefinió antes de entrenar**, por lo
que el cálculo es exploratorio y no una métrica confirmatoria del protocolo.

| Método | Pasos al alcanzar el umbral (media ± DE entre seeds que lo alcanzaron) | Seeds que lo alcanzaron | Pasos por seed |
|---|---:|---:|---|
| DQN | 30.000 ± 14.142 | 2/3 | 0: 40.000; 1: no alcanzado; 2: 20.000 |
| Dueling DQN | 25.000 ± 5.000 | 3/3 | 0: 30.000; 1: 20.000; 2: 25.000 |
| PPO | 16.667 ± 2.887 | 3/3 | 0: 20.000; 1: 15.000; 2: 15.000 |
| Rainbow | No alcanzado | 0/3 | 0, 1 y 2: no alcanzado |
| Random baseline | No aplica | — | No se entrena |

Las medias de bloque se calculan con retornos de episodios de entrenamiento en
DQN/Dueling y con `episode_return_mean` de las iteraciones RLlib en PPO/Rainbow.
Es un indicador aproximado: las métricas de entrenamiento no tienen exactamente
la misma definición entre implementaciones y las políticas de recopilación de
datos pueden explorar.

## Métricas no registradas

- **Tasa de éxito:** no aplicable. En `VizdoomDefendLine-v1`
  (`defend_the_line.cfg`) el escenario no define una condición binaria de éxito
  o victoria: otorga +1 por enemigo abatido y `death_penalty = 1` al morir
  hasta que la salud llega a cero (o se alcanza truncamiento), por lo que el
  rendimiento se evalúa mediante el retorno de episodio.

## Lectura y protocolo

- `± DE entre seeds` es la desviación típica muestral de las tres medias de
  evaluación, una por checkpoint.
- `DE media entre episodios` es la media de la desviación típica de los 50
  episodios de cada checkpoint. Para Random es la desviación típica poblacional
  de sus 50 episodios.
- El hardware usado para los agentes fue NVIDIA GeForce GTX 1060 6 GB con CUDA;
  RLlib registró `cuda:0` en los metadatos. Random no usa GPU.
- El cálculo retrospectivo por seed está en `sample_efficiency_posthoc.csv`.
- Cada modelo usa sus hiperparámetros y arquitectura seleccionados. Se
  mantuvieron el presupuesto de pasos, las seeds de entrenamiento y las
  condiciones de evaluación; la comparación no aísla únicamente el efecto del
  algoritmo.
- Los datos por seed y los metadatos completos están en
  `comparison_runs.csv` y en las carpetas `runs/`.
