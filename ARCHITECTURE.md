# Arquitectura — OpenSet-Gait

Base: fork de [OpenGait](https://github.com/ShiqiYu/OpenGait) (upstream `f754f6f`). Modelo de referencia: **DeepGaitV2 (modo `p3d`)** sobre siluetas, configuración `configs/deepgaitv2/DeepGaitV2_gait3d.yaml`. Evaluación open-set encima de los embeddings (ver `opengait/evaluation/evaluator.py`).

## 1. Diagrama

```mermaid
flowchart TD
    A["Siluetas pkl<br/>[n, s, 64, 44]"] --> T["Transform<br/>BaseSilCutting + aug. (train)"]
    T --> L0["layer0: conv3x3 + BN + ReLU (2D por frame)"]
    L0 --> L1["layer1: 1× BasicBlock2D, 64 ch"]
    L1 --> L2["layer2: 4× BasicBlockP3D, 128 ch, stride 2"]
    L2 --> L3["layer3: 4× BasicBlockP3D, 256 ch, stride 2"]
    L3 --> L4["layer4: 1× BasicBlockP3D, 512 ch"]
    L4 --> TP["TP: max temporal (PackSequenceWrapper)"]
    TP --> HPP["HPP: 16 franjas horizontales"]
    HPP --> FC["SeparateFCs 512→256"]
    FC -->|embed_1| BN["SeparateBNNecks"]
    BN -->|embed_2| E{"use_emb2?"}
    FC -->|embed_1| E
    E -->|embed| ML["Pérdida métrica<br/>Triplet / BHCn / SupCon"]
    E -->|"embed (open_set_loss: true)"| OS["OpenSetLoss / OpenPairLoss / OpenRatioLoss<br/>simulación open-set en el batch<br/>(open_set_keys: una o varias)"]
    BN -->|logits| CE["CrossEntropy (scale 16)"]
    E -->|embed| INF["Inferencia: embeddings [n, 256, 16]"]
    INF --> EV["Evaluador: distancia euclídea por partes<br/>cerrado (R1, mAP) + verificación (EER, TAR@FAR)<br/>+ intrusos open-set"]
```

## 2. Dimensiones (Gait3D, entrenamiento)

Batch del `TripletSampler`: 32 identidades × 4 secuencias → `n = 128`; `s = 30` frames.
Con `DeepGaitV2_Gait3D_OpenSetLoss_SuSampler.yaml` (batches de Su et al.): `TripletNoRepeatSampler`, 128 secuencias distintas con hasta 4 por sujeto (≈42 sujetos), y `s` ∈ [10, 50] sorteado una vez por batch (`unfixed_ordered`, `frames_num_per_batch: true`, `seqL = None`). Las shapes de la tabla no cambian salvo `s`. Con 32 secuencias × 50 frames por GPU no cabe en 24 GB, así que usa `Backbone.use_checkpoint: true`: gradient checkpointing en entrenamiento de `layer0`, `layer1` y cada bloque de `layer2`–`layer4`. Los gradientes son los mismos, y la recomputación se hace con momentum 0 en las BN para no actualizar dos veces sus estadísticas. Pico de unos 8–14 GB por GPU.

| Etapa | Shape | Notas |
|---|---|---|
| Entrada | `[n, 1, s, 64, 44]` | `assert` anchura ∈ {44, 88} |
| layer0 / layer1 | `[n, 64, s, 64, 44]` | |
| layer2 | `[n, 128, s, 32, 22]` | stride espacial 2 |
| layer3 | `[n, 256, s, 16, 11]` | stride espacial 2 |
| layer4 | `[n, 512, s, 16, 11]` | |
| TP (max sobre `s`) | `[n, 512, 16, 11]` | respeta `seqL` |
| HPP (16 bins) | `[n, 512, 16]` | `p = 16` partes |
| `embed_1` (SeparateFCs) | `[n, 256, 16]` | |
| `embed_2`, `logits` (BNNecks) | `[n, 256, 16]`, `[n, 3000, 16]` | 3000 IDs de entrenamiento |

### SwinGait-3D de Su et al. (`Baseline3D` + backbone `SwinGaitSu`)

Port de la implementación propia de SwinGait-3D de Su et al. (ECCV 2024; `prevso1088/open-set-biometrics`, commit 76ea429), para replicar su tabla 4 en Gait3D (CU-123nktjxjyz). Se entrena desde cero; **no** es el `SwinGait` de OpenGait (`models/swingait.py`), que se inicializa desde DeepGaitV2. Con los mismos pesos, la salida del backbone coincide con la del código original (diferencia 0).

```mermaid
flowchart TD
    A["Siluetas 64×44<br/>[n, 1, s, 64, 44]"] --> C1["conv1 + layer1: 1× BasicBlock 2D, 64 ch (por frame)"]
    C1 --> L2["layer2: 4× BasicBlock 3D (Conv3DSimple), 128 ch, stride 2"]
    L2 --> I["Interpolación bilineal a 30×20"]
    I --> PE["PatchEmbed3D (1×2×2) → 256 ch"]
    PE --> L3["layer3: 4× bloque Swin 3D, 8 cabezas, ventana (3, 3, 5)"]
    L3 --> LE["conv 1×1×1 → 512 ch"]
    LE --> L4["layer4: 2× bloque Swin 3D, 16 cabezas"]
    L4 --> TP["TP: max temporal"] --> HPP["HPP: 15 franjas"] --> FC["SeparateFCs 512→512"]
    FC -->|embed_1| ML["Triplet + OpenSetLoss (open_set_loss: true)"]
    FC --> BN["SeparateBNNecks"] -->|logits| CE["CrossEntropy (scale 16)"]
```

| Etapa | Shape |
|---|---|
| Entrada | `[n, 1, s, 64, 44]` |
| conv1 / layer1 | `[n, 64, s, 64, 44]` |
| layer2 | `[n, 128, s, 32, 22]` |
| Interpolación | `[n, 128, s, 30, 20]` |
| PatchEmbed3D / layer3 | `[n, 256, s, 15, 10]` |
| conv 1×1×1 / layer4 | `[n, 512, s, 15, 10]` |
| TP + HPP (15 bins) | `[n, 512, 15]` |
| `embed_1`, `logits` | `[n, 512, 15]`, `[n, 3000, 15]` |

**Entrenamiento** (`configs/swingait/SwinGait3D_Su2024_Gait3D[_OpenSetLoss].yaml`, que solo se diferencian en la pérdida):
- AdamW, lr 3e-4, weight decay 0.02.
- `CosineLRScheduler` de timm con `t_initial` 60k; se avanza por iteración.
- 60k iteraciones.
- Clips de 10–50 frames con **una longitud por batch** (`frames_num_per_batch: true`), apilados en `[n, s, h, w]`.
- `TripletNoRepeatSampler`: batch de 128 secuencias sin repetir, con hasta 4 por sujeto. Como hay sujetos con menos de 4 secuencias, la triplet es `TripletLossSu` (la de Su et al., ancla a ancla).
- Aumentos: perspectiva, volteo y rotación (p = 0.3).
- 13.1 M parámetros en el backbone.
- `use_checkpoint: true`: *gradient checkpointing* en las capas Swin (mismos gradientes). Su et al. usan 8 GPUs con 16 secuencias cada una; aquí son 4 con 32, y sin checkpointing hay OOM en 24 GB (pico con checkpointing ≈ 24 GB por GPU, ~1.9 s/iteración).

**GREW** (`configs/swingait/SwinGait3D_Su2024_GREW*.yaml`: E4.7 sin OSL, E4.8 OSL calibrada, E4.9 OSL con escala genuina en picasso). Mismo modelo y entrenamiento que en Gait3D, con estos cambios (tabla 1 del suplemento de Su para SwinGait en GREW):
- Siluetas GREW-pkl de 64×64, recortadas a 64×44 con `BaseSilCuttingTransform` (entrada `[n, 1, s, 64, 44]`, mismas shapes que arriba).
- Clips de 20–40 frames y coseno de 150k iteraciones (`t_initial` = `total_iter` = 150k); checkpoint cada 10k.
- `SeparateBNNecks` con 20000 clases: `logits` `[n, 20000, 15]` (170.7 M parámetros en total, casi todos en el BNNeck).
- Test con la partición local `datasets/GREW/GREW_local_test.json` (`evaluate_GREW`, sección 4).
- picasso: `picasso/run_experiments.sh` con `DATASET=GREW` extrae `~/fscratch/dataset/GREW/GREW-pkl.tar.gz` en el scratch local del nodo (los datasets se guardan como un único `.tar.gz` por la cuota de ficheros de fscratch).

`embed = embed_2 if use_emb2 else embed_1` se usa tanto en la pérdida métrica como en la inferencia. Upstream entrenaba la triplet siempre con `embed_1`; en este fork solo cambia con `use_emb2: true` (hoy únicamente `DeepGaitV2_Gait3D_SupCons_Euc.yaml`). Con `model_cfg.open_set_loss: true`, el mismo `embed` se entrega además a la pérdida con `log_prefix: open_set`. `model_cfg.open_set_keys` (por defecto `[open_set]`) lista los `log_prefix` que lo reciben, para combinar varias pérdidas open-set sobre los mismos embeddings (p. ej. `[open_set, open_ratio]` para OpenPair v2.a + OpenRatio, cada pérdida con su `log_prefix`); lo admiten `DeepGaitV2` y `HiPoGaitDeepGaitV2`.

### HiPo-Gait (DeepGaitV2) sobre poses (`models/hipogait.py`, `hipo_modules.py`)

Port de `HiPoGaitDeepGaitV2` (Cubero, Castro, Guil, Marín-Jiménez, T-BIOM 2026; GitHub `Nico-Cubero/HiPo-Gait@80227ad`); la variante GaitGL no se incluye. El código se copia literalmente salvo los imports y el gancho open-set. El checkpoint publicado (`HiPoGaitDeepGaitV2-SUSTech1K.pt`) carga en modo estricto y reproduce la tabla V del paper en SUSTech1K (R1 Overall 88.56, R5 96.81, Night 71.44; todas las condiciones a menos de 0.15).

- **Entrada**: heatmaps de ViTPose agrupados en 4 canales de extremidades, `[T, 4, 64, 64]` por secuencia (`SUSTech1K-vitpose-limb4-pkl`): 0 brazo izquierdo (articulaciones COCO 0,1,3,5,7,9), 1 pierna izquierda (11,13,15), 2 brazo derecho (2,4,6,8,10), 3 pierna derecha (12,14,16); cada canal es la suma de las articulaciones del grupo / √n. El fichero original de 5 canales trae además el cuerpo entero, que se descarta al extraer (no lo usa el modelo). `BaseSilCuttingTransform` (divsor 1) → `[n, s, 4, 64, 44]`, que el modelo transpone a `[n, 4, s, 64, 44]`. Mapeo de canales en `model_cfg.body_part_channels` (por defecto el anterior).
- **Red jerárquica**: cada extremidad pasa por su propio `layer0` (conv3x3 1→64, 2D por frame) → fusión LAF (*local attention fusion*) pierna izq. + pierna der. y brazo izq. + brazo der. → `layer1` (BasicBlock2D, 64 ch) por rama → fusión LAF piernas + brazos → tronco DeepGaitV2-P3D compartido (`layer2`–`layer4`, 128/256/512 ch, `layers: [1, 1, 1, 1]`) → TP (max) → HPP 16 → `SeparateFCs` 512→256 (`embed_1`, `[n, 256, 16]`) → `SeparateBNNecks` (`logits` `[n, 250, 16]`).
- Con `open_set_loss: true`, `embed_1` (el de la triplet) se entrega a las pérdidas de `open_set_keys`.
- **Entrenamiento** (`configs/hipogait/`, receta de la tabla II del paper): Adam lr 1e-3, wd 5e-4, 80k iteraciones con hitos 30k/50k/70k, `TripletSampler` 8 × 8, 30 frames (`fixed_ordered`), Triplet m = 0.2 + CE (scale 16, label smoothing), volteo y rotación (p = 0.2), fp16, sync BN. `_release_picasso.yaml` evalúa el checkpoint publicado; `_B16x8` = baseline con batch 16 × 8; `_OpenRatio_B16x8` / `_OpenRatio_B8x8` = + OpenRatioLoss (λ 0.5). picasso: `DATASET=SUSTech1K_pose` en `picasso/run_experiments.sh` (tar de 57 GB con los 4 canales; se extrae en el scratch local del nodo, ~8 min). Tiempos con 4 GPUs: 16 × 8 0.92 s/it en A100 y 0.56 s/it en B200; 8 × 8 0.50 s/it en A100.
- Tests: `python tests/test_hipogait.py` (carga estricta del checkpoint publicado, shapes y gradientes finitos con el gancho open-set).

### DeepGaitV2 en SUSTech1K: entrada de 30 frames (CU-123nktjx7yv)

- **Entrada de entrenamiento**: 30 frames por secuencia, `sample_type: fixed_ordered`, `frames_skip_num: 4`. Se toma una ventana aleatoria de frames consecutivos y de ella 30 en orden, así que en la tabla de dimensiones `s = 30` (`[n, 1, 30, 64, 44]`). El test no cambia: `all_ordered` con un máximo de 720 frames. La config oficial de OpenGait (`DeepGaitV2_sustech1k.yaml`) dice 10 frames, pero los pesos publicados (`DeepGaitV2_30_DA-50000.pt`) solo se reproducen con 30. Con 8 × 8, 50k iteraciones y 30 frames ordenados (`DeepGaitV2_sustech1k_B8x8_30f_meluxina.yaml`, save_name `DeepGaitV2_B8x8_30f`) se obtiene R1 cerrado Overall 82.61, frente a 82.31 de los publicados. Con 10 frames (3 semillas) el TAR@0.1%FAR raw de Overall baja de 57.07 a 22.1 ± 2.4. La variante `fixed_unordered` (`_30f_unord`) es peor. Los modelos de 10 frames quedan como *legacy*.
- **Ajuste fino** desde `./pretrained/DeepGaitV2_B8x8_30f-50000.pt`: 10k iteraciones, lr 0.01 → 1e-3 (5k) → 1e-4 (8k), optimizador y scheduler reiniciados, también con 30 frames. Configs `..._OpenRatio_FT16x8_from30f_meluxina.yaml`, `..._OpenRatio_FT8x8_from30f_meluxina.yaml` y `..._FT16x8_noOSL_from30f_meluxina.yaml`. Nomenclatura de los informes: `DeepV2-B8x8-noOSL+FT-B16x8-OR`, etc.
- **Semilla**: `trainer_cfg.seed` (opcional, 0 por defecto) se suma al rango de cada proceso en `opengait/main.py`. Sin la clave, el comportamiento es el original. Se usa en las réplicas `_s1` (100) y `_s2` (200).
- **MeluXina** (`meluxina/setup_env.sh`, `meluxina/run_meluxina.sh`): EuroHPC, 4 A100 por nodo. El dataset se extrae al SSD del nodo y se sustituye `DATASET_ROOT` en la config, igual que `lumi/run_lumi.sh`. Base de 30 frames 8 × 8: unos 0.13 s/it; 50k iteraciones con evaluaciones cada 5k tardan unas 3 h.

## 3. Funciones de pérdida

Todas operan por parte (`[p, n, c]`) y se suman a la CE del BNNeck (peso 1.0). `OpenSetLoss`, `OpenPairLoss` u `OpenRatioLoss` se suman además a la triplet.

| Tipo (`loss_cfg.type`) | Fichero | Definición |
|---|---|---|
| `TripletLoss` | `losses/triplet.py` | `relu(d_ap − d_an + m)`, `m = 0.2`, media de no-ceros. Registra media/std de `d_ap` y `d_an`. |
| `TripletLossSu` | `losses/triplet_su.py` | Triplet de Su et al. (port de `prevso1088/open-set-biometrics`): mismas tripletas *batch-all* que `TripletLoss`, pero construidas ancla a ancla, así que admite batches con distinto número de secuencias por sujeto (`TripletNoRepeatSampler`). En batches P×K da la misma pérdida. Opciones `metric` (`euc`/`cos`) y `mining` (`batch_all`/`batch_hard`). Se usa en las configs de SwinGait-3D de Su y en `DeepGaitV2_Gait3D_OpenSetLoss_SuSampler.yaml`. |
| `BHCLoss` | `losses/bhc.py` | Batch-hard: `relu(max d_ap − m1) + relu(m2 − min d_an)`; `m1 = 0.2`, `m2 = 0.5` y se duplica cada 20k iteraciones. |
| `BHCLossV2` | `losses/bhcV2.py` | `relu(d_p) + relu(m − d_n)` con margen fijo `m` (config: 10). |
| `BHCLossV3` | `losses/bhcV3.py` | Grouped BHCn (ec. 6 de Aljazaerly et al. 2023): pérdidas promediadas entre partes, después hardest positivo/negativo y al cuadrado; `m = 8`, +2 cada 15k iteraciones. |
| `SupConLoss_Lp` | `losses/supconloss.py` | SupCon con distancia euclídea sobre embeddings normalizados L2, `T = 0.07`. |
| `SupConLoss_Euc` | `losses/supconloss.py` | SupCon con distancia euclídea **sin normalizar**, `T = 1`. Distancia calculada a mano (evita el NaN del gradiente de `torch.cdist` en 0). |
| `CrossEntropyLoss` | `losses/ce.py` | Sobre `logits` del BNNeck, `scale = 16`. |
| `OpenSetLoss` | `losses/open_set.py` | Su et al., ECCV 2024 (port de `prevso1088/open-set-biometrics`). En cada batch, los sujetos se dividen en 4 *folds*; cada fold hace de probes no registrados y el resto aporta una plantilla media (primera mitad de sus secuencias) y probes registrados (segunda mitad). Puntuación `s = 1/(1+d)`. **IDL**: DIR suave = `σ(β·(r − rango_suave))·σ(α·(s_match − θ))`, con cada puntuación no registrada como umbral θ. **RTM**: media de las puntuaciones no registradas ponderada por `softmax(−d)` sobre la galería (el paper escribe `softmax(s)`). `loss = w_det·(1 − DIR) + λ·RTM` por parte (`w_det = det_weight`, 1 por defecto). Con `identification: false` se elimina el factor de identificación y DIR pasa a ser solo la detección `σ(α·(s_match − θ))` ([EXP] OpenSetLoss sin identificación: `SwinGait3D_Su2024_Gait3D_OpenSetLoss_NoId_w{1,4,10}.yaml`). Gait3D: `α = 6`, `β = 0.2`, `γ = 6` (rango suave), `λ = 4`, `r = 1`. Config: `DeepGaitV2_Gait3D_OpenSetLoss.yaml` (Triplet m=0.2 + CE + OpenSetLoss, peso 1 cada una); `DeepGaitV2_Gait3D_OpenSetLoss_SuSampler.yaml` igual pero con los batches de Su (`TripletNoRepeatSampler` + `TripletLossSu`, 10–50 frames ordenados). SwinGait-3D: `α = γ = 9` y 15 partes, como en su config publicada (la tabla 1 del suplemento dice 6). Registra además `Id` (media de `S_id`) y `Det` (media de `S_det`), sin gradiente. **IDL calibrada** (opcional, desactivada por defecto): `scale_invariant: true` usa `d' = d / media(d)` (media sin gradiente, por parte y fold) en las puntuaciones y en los pesos de la RTM (`softmax(−rtm_softmax_scale·d')`), así que ni la IDL ni la RTM dependen de la escala del embedding; `rank_self_term: false` quita del rango suave el término de la propia plantilla (σ(0) = 0,5). `SwinGait3D_Su2024_Gait3D_OpenSetLoss_Calib.yaml`: `α = 20`, `γ = 30`, `β = 1`, `rtm_softmax_scale = 10`, elegidos offline para que `Id` y `Det` varíen décimas durante el entrenamiento. **Escala de referencia genuina** (E4.6): `scale_reference: genuine` divide por la media de las distancias de los pares genuinos (registrados) en lugar de la de todos los pares, de modo que los genuinos quedan en `d' ≈ 1` y los intrusos por encima, y la RTM conserva margen (con la media de todos, dominada por impostores, los intrusos quedan en `d' ≈ 1` y la RTM se aplana); `scale_detach: false` deja pasar el gradiente por esa media, así que la pérdida es exactamente invariante a la escala y no puede inflar las distancias. `SwinGait3D_Su2024_Gait3D_OpenSetLoss_GenNorm_picasso.yaml`: E4.5 + estas dos opciones, 8 GPUs × 16 secuencias (sin gradient checkpointing), lanzado en picasso con `picasso/run_experiments.sh` (Slurm). |
| `OpenPairLoss` | `losses/open_pair.py` | Pérdida *open-pair* propia: hinge por pares entre cada probe registrado $x_m$ y cada no registrado $x_u$, `max(0, d(x_m, g_y) − min_{g∈G} d(x_u, g) + m_open)`, para que exista un único umbral global que separe genuinos de intrusos. Misma simulación open-set en el batch que `OpenSetLoss` (4 *folds*, plantilla media de la primera mitad de secuencias, probes registrados la segunda mitad, el fold hace de no registrados) y misma distancia euclídea sin normalizar por parte. `reduction: nonzero` (por defecto) promedia solo los pares activos, como `TripletLoss`; `mean` promedia todos los pares (fórmula literal). Registra `active_frac`, `d_gen` (media de distancias genuinas) y `d_nm_min` (media de la distancia del no registrado a la galería más cercana). Configs: `GaitBase_Su2024_Gait3D_OpenPair.yaml` (GaitBase = `Baseline` + `ResNet9` con `open_set_loss: true`, port del `gaitbase_gait3d_open_set.yaml` de Su con su OpenSetLoss sustituida; SGD lr 0.1, 60k iters) y `SwinGait3D_Su2024_Gait3D_OpenPair.yaml` (resto idéntico a `..._OpenSetLoss.yaml`); en ambos TripletSu m=0.2 + CE + OpenPair `m_open = 0.2`, λ = 0.5 vía `loss_term_weight`. `GaitBase_GREW_OpenPair_picasso.yaml`: `gaitbase_da_grew.yaml` de OpenGait (180k iters, SGD lr 0.1, 80k/120k/150k, clips 20–40, 20000 clases) + OpenPair, con el sampler de Su (`TripletNoRepeatSampler` + `TripletLossSu`) porque el 31 % de los sujetos de GREW train tienen < 4 secuencias y `TripletSampler` las repetiría en plantilla y probe; test en la partición local (`evaluate_GREW`); picasso con 4 GPUs × 32 secuencias (mismo batch global que 8 × 16). `trainer_cfg.tb_scalar_iter: 1` escribe en TensorBoard todos los escalares de las pérdidas en cada iteración (imágenes y log de texto siguen cada `log_iter`). **Banco de memoria** (`memory_bank: true`, `num_classes`, `bank_momentum`, desactivado por defecto): la galería del batch tiene ~24 plantillas y la de test ~800, así que el `min_g d(x_u, g)` del batch sobrestima la distancia al intruso más cercano (OpenPair a 60k: hueco medio 0.197 en entrenamiento frente a 0.025 en test de Gait3D; intruso más cercano 1.37 entre 24 plantillas frente a 1.09 entre las 2999 identidades de entrenamiento y 1.10 en test). Con el banco, G = plantillas del batch ∪ {b_j : j ≠ y(x_u), j ya vista}, con `b_j` = media móvil (`b_j ← μ·b_j + (1−μ)·media del batch`, μ = `bank_momentum` = 0.5) del `embed_1` de cada identidad de entrenamiento: mismo tipo de plantilla y misma distancia que el término genuino, que sigue usando la plantilla del batch. El banco (`[p, num_classes, c]`) no recibe gradiente, se actualiza fuera de sitio tras la pérdida con el batch completo reunido de todas las GPUs (idéntico en todas) y no se guarda en el checkpoint (se reconstruye en ~100 iteraciones al reanudar); requiere etiquetas = índice de clase (`CollateFn`). Registra además `d_nm_min_batch` (solo plantillas del batch), `nm_from_bank` (fracción de intrusos cuyo mínimo da el banco) y `bank_filled`. Se descartaron los pesos de la CE como *proxies*: sus distancias están desplazadas respecto a las de plantillas (propia −0.08, ajena más cercana +0.06). Config: `GaitBase_Su2024_Gait3D_OpenPair_Bank.yaml` (= `GaitBase_Su2024_Gait3D_OpenPair.yaml` + banco, `num_classes: 3000`, m = 0.2); descartado. **v2** (desactivado por defecto): `scale_reference: genuine` divide, por fold y parte, todas las distancias por la media de las genuinas (`scale_detach: false`: invariante a la escala, sin gradiente radial, como E4.6; registra `scale`), y `tail_frac: β` limita la hinge, por fold y parte, a los ⌈β·\|P_NM\|⌉ intrusos de menor `d_nm` (sustituto del AUC parcial con FPR ∈ [0, β]). Config: `GaitBase_Su2024_Gait3D_OpenPair_v2.yaml` (ambas, m = 0.2 relativo, β = 0.25, `save_iter: 2000`). **v2.a**: `nm_sequences: true` busca el `d_nm` de cada intruso entre las plantillas del fold ∪ todas las secuencias individuales de los sujetos conocidos del batch (~4× candidatos, modelo actual, con gradiente; registra `d_nm_min_tmpl` y `nm_from_seq`), para reducir el sesgo de valor extremo sin banco. Config: `GaitBase_Su2024_Gait3D_OpenPair_v2a.yaml` (v2 + `nm_sequences`). `DeepGaitV2_sustech1k_OpenPair_v2a[_picasso].yaml`: config oficial de OpenGait `DeepGaitV2_sustech1k.yaml` (P3D, `TripletSampler` 8 × 8, 10 frames, `TripletLoss` + CE, lr 0.1, 50k) + OpenPair v2.a con λ = 0.5 y `open_set_loss: true`; con 8 identidades por batch cada fold tiene 2 identidades no registradas (16 intrusos, cola de 4) y 6 registradas. La versión `_picasso` lee el tar de solo siluetas (`06-*-Camera-Sils_aligned.pkl`, un pkl por secuencia, así que sin `data_in_use`; `DATASET=SUSTech1K` en `picasso/run_experiments.sh`). `DeepGaitV2_sustech1k[_OpenPair_v2a]_B32x4*.yaml`: mismo modelo con `TripletSampler` 32 × 4 (batch global 128, como GaitBase/SwinGait-3D), `save_iter: 5000` y `tb_scalar_iter: 1` (baseline sin OSL en siroco, 50k; OpenPair en picasso, 60k con hitos 20k/40k/50k); `_test.yaml` = misma config con `eval_func: evaluate_SUSTech1K`. Variantes `_NoNight`: `data_cfg.train_exclude_types: [nt]` (`data/dataset.py`, solo en entrenamiento) descarta las carpetas de tipo que contienen la subcadena dada (188 secuencias nocturnas de 16 de las 250 IDs de entrenamiento; las IDs se conservan con sus secuencias `00-nm`) y deja el test intacto; ambas a 50k con hitos 20k/30k/40k y `evaluate_SUSTech1K` durante el entrenamiento. `DeepGaitV2_sustech1k[_OpenPair_v2a]_B{16x8,32x8}_picasso.yaml` (y `DeepGaitV2_sustech1k_B16x8.yaml` para siroco): barrido de forma del batch P × K con el resto igual a las `_NoNight` pero con noche (50k, hitos 20k/30k/40k, lr 0.1 sin escalar). |
| `OpenRatioLoss` | `losses/open_ratio.py` | Pérdida *open-ratio* propia: la misma hinge por pares que `OpenPairLoss`, pero sobre el logaritmo del *ratio test* de Lowe (mejor / segunda distancia), que es invariante a la escala del embedding. Puntuación de rango 1 `s(x, j) = log d(x, g_j) − log min_{j'≠j} d(x, g_j')`. Para un probe registrado, `s_gen = log d(x_m, g_y) − log min_{j≠y} d(x_m, g_j)`; para un no registrado, `s_nm = log d_(1)(x_u) − log d_(2)(x_u)` con sus dos identidades más cercanas. `loss = max(0, s_gen − s_nm + m)` sobre todos los pares (x_m, x_u) del fold, con `log(d + eps)`, eps = 1e-6. Así, un único umbral sobre el ratio (el `ratio` de `score_norm.py`) acepta genuinos y rechaza intrusos. Misma simulación open-set que `OpenPairLoss` (`split_fold`: 4 folds, plantilla media de la primera mitad, probes registrados la segunda mitad) y distancia euclídea por partes promediada sobre partes. Opciones: `margin` (0.1), `reduction` (`nonzero`/`mean`), `tail_frac` (⌈β·\|P_NM\|⌉ intrusos de menor `s_nm` por fold), `nm_sequences` (la distancia a cada identidad conocida es el mínimo entre su plantilla y cada una de sus secuencias del batch, para el término genuino y el de intrusos) y `detach_second` (sin gradiente por la segunda distancia `d_(2)` de los intrusos: solo se aleja `d_(1)`). Calcula en float32 aunque entrene en fp16. Registra `active_frac`, `s_gen`, `s_nm` y `misranked_frac` (fracción de probes registrados con `s_gen > 0`, es decir, con otra identidad más cerca). Configs (λ = 0.5, m = 0.1, β = 0.25, `nm_sequences`): DeepGaitV2 SUSTech1K `DeepGaitV2_sustech1k_OpenRatio_B16x8_picasso.yaml` (variante A), `..._OpenPair_v2a_OpenRatio_B16x8_picasso.yaml` (B: + OpenPair v2.a, `open_set_keys: [open_set, open_ratio]`), `..._OpenRatio_B8x8_lumi.yaml` (C: batch oficial 8 × 8) y `..._OpenRatio_FT16x8_lumi.yaml` (D: ajuste fino de 10k desde los pesos oficiales de OpenGait, lr 0.01 → 1e-3 (5k) → 1e-4 (8k), optimizador y scheduler reiniciados); HiPo-Gait `configs/hipogait/*OpenRatio*`. **Banco de memoria** (`memory_bank: true`, `num_classes`, `bank_momentum`, `bank_start_iter`, `bank_center`; desactivado por defecto): cada probe (registrado o intruso) se compara con una plantilla por identidad de entrenamiento, la del batch (con gradiente) para las identidades de la galería del fold y la EMA del banco (constante) para las demás; la propia identidad siempre se excluye. El banco se llena desde la primera iteración y se usa desde `bank_start_iter` (contado por la pérdida, se reinicia al reanudar; no se guarda en el checkpoint). Registra `bank_active`, `bank_filled`, `nm_from_bank`, `gen_from_bank`, `bank_drift` (distancia entre la plantilla guardada de cada identidad revisitada y su media actual) y `bank_drift_rel` (÷ distancia genuina media). `bank_center: true` resta la media del batch (por parte y canal) al empezar `forward`: no cambia las distancias del batch, pero el banco se guarda y compara en coordenadas centradas. Es necesario porque `embed_1` puede trasladarse libremente (la triplet es invariante a traslaciones y el BNNeck quita la media antes de la CE): en el piloto sin centrar (GaitBase Gait3D, μ = 0.2, desde 20k) la media global se desplazó ~12 cada 5000 iteraciones frente a 0.46 de las plantillas centradas, `bank_drift_rel` fue 4–6 y la pérdida se satisfacía alejando toda la nube de las plantillas viejas (\|media\| 5 → 36 a 60k, desbordando el evaluador fp16). `bank_scale: true` (requiere `bank_center`) divide además los embeddings centrados por un único escalar, la RMS de las normas por parte del batch: los log-ratios del batch no cambian y el banco queda invariante también a un reescalado global. Motivo: con solo centrado el banco funcionó (`bank_drift_rel` 0.45–0.50, `nm_from_bank` ≈ 1) pero el espacio se encogió al activarse (distancia media entre pares 1.77 → 0.47), R1 cerrado bajó a 61.8 (noOSL 64.1) y el FNIR no mejoró: embeddings actuales más pequeños que las plantillas antiguas hacen que todo el banco parezca lejano. Configs: `GaitBase_Su2024_Gait3D_OpenRatio_Bank[_seed1,_seed2]_picasso.yaml` (sin centrar, control), `GaitBase_Su2024_Gait3D_OpenRatio_BankC_picasso.yaml` (centrado) y `GaitBase_Su2024_Gait3D_OpenRatio_BankCS_picasso.yaml` (centrado y normalizado); BankCS en otros backbones: `swingait/SwinGait3D_Su2024_Gait3D_OpenRatio_BankCS_picasso.yaml` (SwinGait-B32x4, Gait3D) y `swingait/SwinGait3D_B1442_C2_GREW_OpenRatio_BankCS_lumi.yaml` (SwinGait2s-B32x4, GREW, fase 2, 20000 identidades: cada una se visita cada ~625 iteraciones). Vigilancia de la deriva (solo con `memory_bank`, se registra sin afectar a la pérdida): `raw_mean_norm`, `raw_rms` y `raw_mu_rel` sobre los embeddings brutos, antes de centrar y escalar (el espacio que ve el evaluador: con el banco sin centrar, la media pasó de 5 a 36 y desbordó el fp16 del test), y `bank_age` (iteraciones desde la última actualización de cada plantilla revisitada). `misc/check_bank_drift.py` lee el log y da OK/WARN/CRIT por `bank_drift_rel`, `raw_mean_norm`, `raw_rms`, `triplet_mean_dist`, `nm_from_bank`, `softmax_loss` y pérdidas no finitas, comparando con las iteraciones previas a la activación del banco (validado con los logs de Bank, BankC y BankCS de Gait3D: CRIT, CRIT y OK). Con `--follow` corre en segundo plano dentro del job y escribe una línea cada 30 min. Al reanudar, `lumi/run_lumi.sh` desplaza `bank_start_iter` por la iteración restaurada y espera al menos una vuelta de identidades, porque el banco no se guarda en el checkpoint. Test: `python tests/test_open_ratio_loss.py` (bucles literales como referencia en float64, invariancia a la escala, gradientes, banco frente a referencia literal, deriva, invariancia a traslaciones con `bank_center` y a escala con `bank_scale`, métricas de vigilancia). |

## 4. Evaluación open-set (`opengait/evaluation/openset.py`)

```mermaid
flowchart LR
    E["embeddings [N, 256, 16]"] --> D["cuda_dist: probe × galería COMPLETA<br/>(una sola vez)"]
    D --> C["Cerrado: R1/5/10, mAP, mINP"]
    D --> S["Por partición: columnas de IDs<br/>desconocidos eliminadas"]
    S --> M["R1 conocidos · EER, TAR@FAR (pares)<br/>DIR/FNIR@FPIR, OSCR, AUROC (d_min)"]
    M --> A["media ± std por ratio → log, TensorBoard<br/>roc_data/{dataset}_{save_name}_openset.pkl"]
```

- **Particiones**: para cada `unknown_ratio` (por defecto 10/30/50 %), `n_splits` (10) conjuntos aleatorios de IDs desconocidos, con semilla fija, tomados de las identidades del probe. Sus secuencias salen de la galería; todos los probes se conservan. Un probe es *conocido* si y solo si su ID sigue en la galería reducida. Además se calcula `legacy10` (último 10 % de IDs ordenados), la partición del código anterior, para comparar con resultados previos.
- **Regla de decisión**: el probe se acepta si `d_min < τ`, siendo `d_min` la distancia al vecino más cercano de la galería; si se acepta, se identifica con ese vecino. DIR@FPIR=x fija τ para que, como mucho, una fracción x de los probes desconocidos se acepte.
- **Protocolo `su2024`** (Su et al., ECCV 2024; también LocalScore, arXiv 2602.01012), para comparar con la literatura. Se calcula junto al anterior (`su2024: true` por defecto):
  - el 21.5 % de las IDs son desconocidas, con 50 particiones. En Gait3D son **las publicadas por Su et al.** (`datasets/Gait3D/su2024_nonmated_ids.json`, convertidas de su `openset_nonmated.npy`; `su2024_splits: official`); en GREW, el complemento de las 1288 IDs registradas de Su (78.5 % no registradas); en SUSTech1K, 50 particiones propias fijas de 172 de las 800 IDs de test (`datasets/SUSTech1K/su2024_nonmated_ids.json`, `default_rng(0)`, Su no publicó ninguna); en otros datasets, aleatorias (seed 0);
  - la galería se reduce a una **plantilla media por identidad** (`subject_templates`), y la distancia probe × plantilla se calcula una sola vez;
  - FNIR@1 % y 5 % FPIR, con rank R = 1 y R = 20 (claves `*_r20`; Su et al. usan R = 20: el probe acierta si su puntuación genuina supera el umbral y su identidad está entre las R primeras);
  - umbral como en el código de Su (`threshold_rule: su2024`): con k = ⌊FPIR·n⌋ intrusos permitidos, se acepta d ≤ k-ésima `d_min` desconocida más baja. El protocolo unificado sigue con `strict` (d < (k+1)-ésima);
  - el `rank1` de su2024 es contra las plantillas; el R1 que publican Su et al. es el cerrado (galería completa);
  - verificado contra `compute_dir_far` del repositorio de Su (diferencia 0 en las 50 particiones);
  - se resume con la mediana (`results['su2024']['median']`) ± std, como Su et al., y con la media ± IC 95 % (`ci95` = 1.96·std/√50), como LocalScore.
  - **Variantes de puntuación** (`su2024_similarity` × `su2024_localscore_k`, por defecto las cuatro; clave `su2024[_cos][_ls{k}]`):
    - `euc`: plantilla = media de los embeddings, `s = 1/(1+d)` con la distancia euclídea por partes (ec. 6 de Su et al.; mismas métricas que ordenar por `d`).
    - `cos`: plantilla = media de los embeddings normalizados L2 por parte, similitud coseno por partes (ec. 1 de LocalScore).
    - LocalScore *k* (arXiv 2602.01012, ec. 4): `t = s + 1[sujeto top]·s⁽ᵏ⁾`, con `s⁽ᵏ⁾` la k-ésima mayor similitud del probe con las **secuencias** de la galería, sin usar etiquetas. Se recalcula por partición, sin las secuencias de los sujetos desconocidos (`localscore_dist`). No cambia el Rank-1, solo la puntuación de detección.
- **Configuración** (opcional, en `evaluator_cfg`):
  ```yaml
  openset_cfg:
    unknown_ratios: [0.1, 0.3, 0.5]
    n_splits: 10
    seed: 0
    fpir: [0.01, 0.1]
    far: [0.01, 0.001]
    legacy_split: true
    su2024: true
    su2024_similarity: [euc, cos]
    su2024_localscore_k: [0, 1]
    su2024_splits: official   # o ruta a un json {"nonmated_ids": [[...], ...]}, o null (aleatorias)
    dir_ranks: [1]            # su2024: [1, 20]
    threshold_rule: strict    # su2024: su2024
    output_dir: roc_data
  ```
- **Salida pkl**: `results[split]` contiene `unknown_ids`, `metrics` y `curves` por partición (curva DIR–FPIR, `d_min`, `is_known`, `correct`, ROC de verificación submuestreada) y `summary` (media, std). También guarda `probe_features`, `gallery_features`, `probe_lbls` y `gallery_lbls` (galería completa), con las mismas claves que los pkl antiguos.
- Integrado en `evaluate_Gait3D` y `evaluate_GREW` a través de `closed_and_openset` (cerrado + open-set sobre la misma matriz de distancias). CCPG y CCGR-MINI se conectaron al preparar los datos (CU-123nktjx7ym):
  - **CCPG** (`evaluate_CCPG`): mantiene el R1 cerrado oficial. La línea que se publica es `===Rank-1 (Exclude identical-view cases)===`; no confundirla con `Include` ni con la variante ReID.
    - A eso añade `su2024` por condición (`CCPG_CONDITIONS`):
      - CL: `U0_D0_BG`, `U0_D0` → `U1_D1`, `U2_D2`, `U3_D3`
      - UP: `U3_D3` → `U0_D3`
      - DN: `U1_D0` → `U1_D1`
      - BG: `U0_D0_BG` → `U0_D0`
    - Usa una plantilla media por sujeto con todas sus vistas y 50 particiones fijas del 21.5 % (22 de los 100 IDs de test).
    - Calcula además `All`, con las sondas de las 4 condiciones juntas. Cada sonda se puntúa contra las plantillas de su condición (`ccpg_all_distances`; sin plantilla, `CCPG_NO_TEMPLATE` = 1e6) y hay un umbral común.
    - Guarda `roc_data/CCPG_<save_name>_openset.pkl` con features, labels, types y views.
  - **CCGR-MINI** (`evaluate_CCGR_MINI`): la galería es `GALLERY_SET` de `datasets/CCGR-MINI/CCGR-MINI.json` (2 secuencias por ID) y el resto del test son probes. Usa `closed_and_openset` (`legacy_split: false`) con 50 particiones fijas (86 de los 399 IDs presentes; falta el 803).
  - `score_norm.py` admite `CCPG`, por condición y con `All`.
- **SUSTech1K** (`evaluate_SUSTech1K`, CU-123nktjx7yv): R1 cerrado oficial sin cambios (`evaluate_indoor_dataset`: galería `00-nm`, por pares de vistas excluyendo la misma vista) + protocolo `su2024` (solo `euc`, sin LocalScore) con una plantilla media por sujeto sobre todas sus secuencias `00-nm` (todas las vistas) y las mismas 50 particiones fijas del 21.5 % para todas las condiciones. Los probes de cada condición (`SUSTECH1K_PROBES`: Normal `01-nm`, Bag, Clothing, Carrying, Umbrella, Uniform, Occlusion, Night, por subcadena del tipo como el protocolo oficial, todas las vistas) se puntúan por separado, más `Overall` (todos los `01`–`04`) y `OverallNoNight` (Overall sin los tipos con `nt`, misma galería): los 58 sujetos de noche dan los intrusos más cercanos a la galería y fijan el umbral de FPIR de toda condición en la que entran (baseline oficial de OpenGait: FNIR@1% Overall 92.70 frente a 22.68 sin noche). Claves `su2024_<condición>`. FNIR@1% solo es fiable en Overall y Carrying (pocos probes no registrados en el resto).
- **GREW local** (`configs/deepgaitv2/DeepGaitV2_grew_openset.yaml`, `eval_func: evaluate_GREW`): el probe oficial solo se puntúa en el servidor remoto, así que se evalúa con la galería oficial, que tiene una secuencia `01` y otra `02` por cada una de las 6000 IDs de test. `01` hace de galería y `02` de probe; un único match por probe. La partición `datasets/GREW/GREW_local_test.json` quita el probe oficial (`probe`) del `TEST_SET` para no extraer sus embeddings. `legacy10` desactivado por defecto.
- **Normalización post-hoc de puntuaciones** (`opengait/evaluation/score_norm.py`, sin entrenar): vuelve a puntuar un `roc_data/<dataset>_<save_name>_openset.pkl` con las mismas plantillas, particiones y métricas de `su2024` (Gait3D/GREW con `run_su2024` `euc`; SUSTech1K por condición), sustituyendo la puntuación por una normalizada por probe con estadísticos calculados solo sobre las plantillas registradas en cada partición: `raw` (−1/(1+d), reproduce los resultados guardados), `znorm`, `topk<K>`, `second_best` (d − distancia mínima a las *otras* plantillas registradas: mejor menos segunda para la identidad de rango 1; normalización de cohorte tipo *ratio test*, no un margen de pérdida), `ratio` (d / mínima a las otras: *ratio test* de Lowe d1/d2, invariante a la escala), `sb_meannorm` (`second_best` / distancia media del probe), `scale_med` (d / mediana de las distancias del probe: solo escala global), `scale_k<K>` (d / media de las K plantillas más cercanas tras la mejor: escala local) y `hyb<α>` (d·(d / mínima a las otras)^α: α = 0 da el orden de `raw` y α → ∞ el de `ratio`; conserva la distancia absoluta que `ratio` pierde). Todas conservan el orden por probe (R1 y DIR@rango iguales). En SUSTech1K `second_best`/`ratio` absorben el desplazamiento de escala de la noche (baseline 8x8 Overall FNIR@1% 92.70 → 33.63) y anulan la ventaja de OpenPair. En Gait3D y GREW (GaitBase, SwinGait-3D de una y dos fases, 10 modelos) `ratio` solo ayuda a los modelos débiles (GaitBase GREW FNIR@1% −6.0), es neutro o perjudicial en SwinGait y baja el AUROC 3–4 puntos en todos; `scale_med` es peor que `raw`; `hyb0.5` baja FNIR@1% en 9/10 modelos (−1.5 a −5.1) sin bajar el AUROC, y con ella OpenPair v2.a mantiene una ventaja significativa en 4/5 backbones (menor que con `raw`; en SwinGait de dos fases en GREW sigue peor). α se eligió mirando el test: usar 0.5 fijo o ajustarlo en validación. Análisis: `misc/score_norm/analyse_ratio.py` y `analyse_hybrid.py`.
- **LUMI** (EuroHPC, LUMI-G: 8 GCDs = 4 × MI250X por nodo, ROCm): `lumi/setup_env.sh` crea en el nodo de login el venv `/scratch/project_465003871/venv_opengait` (Python 3.11 de Cray + torch 2.7.1+rocm6.3; los contenedores no funcionan con acceso EFP). `lumi/run_lumi.sh` es el equivalente de `picasso/run_experiments.sh`: extrae el dataset al `/tmp` del nodo, lanza `torchrun` con 8 procesos, retoma desde el último checkpoint (con optimizador y scheduler) y tiene un modo `SMOKE=1` de 30 iteraciones. Las configs `_lumi.yaml` usan `evaluator_cfg.sampler.batch_size: 8` (uno por GCD).
- Tests: `python tests/test_openset.py` (embeddings perfectos, aleatorios, DIR@FPIR —también con rank R y regla de umbral de Su— y LocalScore calculados a mano, particiones fijas, ausencia de fugas, reproducibilidad de particiones).
