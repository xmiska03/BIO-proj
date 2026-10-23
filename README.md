# Robustnost detektoru deepfake obličejů vůči kompresi a opakovanému sdílení

Cílem projektu je otestovat, jak základní obrazové operace ovlivňují úspěšnost detektorů deepfake obličejů, a navrhnout opatření, které jejich robustnost zlepší.

## Detektory

| Detektor | Publikace | Konference | Implementace |
|---|---|---|---|
| **Effort (CLIP ViT-L/14)** | [Orthogonal Subspace Decomposition for Generalizable AI-Generated Image Detection](https://arxiv.org/abs/2411.15633) | ICML 2025 | [DeepfakeBench](https://github.com/SCLBD/DeepfakeBench/tree/main) |
| **UCF** | [UCF: Uncovering Common Features for Generalizable Deepfake Detection](https://ieeexplore.ieee.org/document/10377430) | ICCV 2023 |[DeepfakeBench](https://github.com/SCLBD/DeepfakeBench/tree/main) |
| **GenD-PE-L** | [Deepfake Detection that Generalizes Across Benchmarks](https://arxiv.org/abs/2508.06248) | WACV 2026 | [GenD](https://github.com/yermandy/GenD/tree/main) |
| **GenD-CLIP-L/14** | [Deepfake Detection that Generalizes Across Benchmarks](https://arxiv.org/abs/2508.06248) | WACV 2026 | [GenD](https://github.com/yermandy/GenD/tree/main) |

## Datové sady

- DeepFakeFace
  - V projektu je použita podmnožina manuálně vybravých 300 vhodných vzorků.
  - Odkaz: https://huggingface.co/datasets/OpenRL/DeepFakeFace
  - `manually_select_dff.py`

- Human-Indistinguishable Deepfake (HiDF)
  - V projektu je použita podmnožina 300 vzorků.
  - Odkaz: https://github.com/DSAIL-SKKU/HiDF
  - `download_hidf.py`

<table>
  <tr>
    <th>Dataset</th>
    <th>Kategorie</th>
    <th>Třída</th>
    <th align="right">Počet</th>
  </tr>
  <tr>
    <td rowspan="5"><strong>DeepFakeFace</strong></td>
    <td>wiki</td>
    <td>Real</td>
    <td align="right">150</td>
  </tr>
  <tr><td>text2img</td><td>Fake</td><td align="right">50</td></tr>
  <tr><td>inpainting</td><td>Fake</td><td align="right">50</td></tr>
  <tr><td>insight</td><td>Fake</td><td align="right">50</td></tr>
  <tr>
    <td></td>
    <td></td>
    <td align="right"><strong>300</strong></td>
  </tr>
  <tr>
    <td rowspan="3"><strong>HiDF</strong></td>
    <td>real</td>
    <td>Real</td>
    <td align="right">150</td>
  </tr>
  <tr><td>fake</td><td>Fake</td><td align="right">150</td></tr>
  <tr>
    <td></td>
    <td></td>
    <td align="right"><strong>300</strong></td>
  </tr>
  <tr>
    <td></td>
    <td><strong>Celkem</strong></td>
    <td></td>
    <td align="right"><strong>600</strong></td>
  </tr>
</table>

## Vytvoření degradační sady
 - `degrade_datasets.py` - ze základních datasetů vytvoří nové datasety (HiDF_jpeg_85, HiDF_jpeg_70, ...)

<table>
  <tr>
    <th>Operace</th>
    <th>Parametr</th>
    <th>Přípona</th>
  </tr>
  <tr>
    <td rowspan="5"><strong>JPEG komprese</strong></td>
    <td>kvalita 85%</td>
    <td>_jpeg_85</td>
  </tr>
  <tr><td>kvalita 70%</td><td>_jpeg_70</td></tr>
  <tr><td>kvalita 50%</td><td>_jpeg_50</td></tr>
  <tr><td>kvalita 30%</td><td>_jpeg_30</td></tr>
  <tr><td>kvalita 10%</td><td>_jpeg_10</td></tr>
  <tr>
    <td rowspan="5"><strong>Změna rozlišení</strong></td>
    <td>zmenšení na 80%</td>
    <td>_resize_80</td>
  </tr>
  <tr><td>zmenšení na 65%</td><td>_resize_65</td></tr>
  <tr><td>zmenšení na 50%</td><td>_resize_50</td></tr>
  <tr><td>zmenšení na 30%</td><td>_resize_30</td></tr>
  <tr><td>zmenšení na 15%</td><td>_resize_15</td></tr>
  <tr>
    <td rowspan="4"><strong>Simulace opakovaného sdílení*</strong></td>
    <td>1 cyklus</td>
    <td>_sharing_1</td>
  </tr>
  <tr><td>2 cykly</td><td>_sharing_2</td></tr>
  <tr><td>4 cykly</td><td>_sharing_4</td></tr>
  <tr><td>8 cyklů</td><td>_sharing_8</td></tr>
  <tr>
    <td rowspan="3"><strong>Přidání gaussovského šumu</strong></td>
    <td>šum se standardní odchylkou 5</td>
    <td>_noise_5</td>
  </tr>
  <tr><td>šum se standardní odchylkou 15</td><td>_noise_15</td></tr>
  <tr><td>šum se standardní odchylkou 40</td><td>_noise_40</td></tr>
</table>

*V každém cyklu proběhne zmenšení na 90% a JPEG komprese s 50% kvalitou.

## Předzpracování

- stáhnout soubor [shape_predictor_81_face_landmarks.dat](https://github.com/SCLBD/DeepfakeBench/releases/download/v1.0.0/shape_predictor_81_face_landmarks.dat) do `external/DeepfakeBench/preprocessing/dlib_tools`
- aplikovat patch na preprocessing script, aby nezpracovával `.mp4` vida, ale `.jpg` obrázky:

```bash
patch external/DeepfakeBench/preprocessing/preprocess.py < patches/preprocessing_changes.patch
```
- v souboru `external/DeepfakeBench/preprocessing/config.yaml` nastavit na 4. řádku  `default: 'DeepFakeFace'` (nebo `default: 'HiDF'`) a na 7. řádku `default: '../../../data'`

- předzpracování aktuálně nastaveného datasetu:

```bash
cd external/DeepfakeBench/preprocessing
python preprocess.py
```

### Vytvoření JSONů pro předzpracované datasety

```bash
python scripts/prepare_deepfakebench.py --use-preprocessed
```

## Metacentrum setup

Zkopírování projektu včetně submodulů `DeepFakeBench` a `GenD`:

```bash
rsync -avR \
  external \
  scripts \
  data \
  xmachu05@skirit.metacentrum.cz:/auto/brno2/brno2/xmachu05/BIO/project/
```

Interaktivní CPU job:

```bash
qsub -I \
  -l select=1:ncpus=4:mem=16gb:scratch_local=20gb \
  -l walltime=03:00:00
```

Nastavení dočasné složky:

```bash
mkdir -p "$SCRATCHDIR/tmp"
export TMPDIR="$SCRATCHDIR/tmp"
```

Vytvoření prostředí DeepFakeBench:

```bash
module add mambaforge

mamba create \
  -p /storage/brno2/home/xmachu05/envs/deepfakebench \
  python=3.9 pip -y

mamba activate /storage/brno2/home/xmachu05/envs/deepfakebench
```

Instalace dlib a nástroje patchelf přes Mambu:

```bash
mamba install -c conda-forge dlib=19.24.2 patchelf -y
```

Instalace Python knihoven pomocí upraveného install.sh:

```bash
cd /auto/brno2/brno2/xmachu05/BIO/project

bash external/DeepfakeBench/install.sh
```

Oprava PyTorch:

```bash
LIB="$CONDA_PREFIX/lib/python3.9/site-packages/torch/lib/libtorch_cpu.so"

patchelf --clear-execstack "$LIB"
```

Stažení modelu pro dlib:

```bash
cd /auto/brno2/brno2/xmachu05/BIO/project/external/DeepfakeBench

mkdir -p preprocessing/dlib_tools

curl -fL \
  https://github.com/SCLBD/DeepfakeBench/releases/download/v1.0.0/shape_predictor_81_face_landmarks.dat \
  -o preprocessing/dlib_tools/shape_predictor_81_face_landmarks.dat
```

Stažení CLIP ViT-L/14:

```bash
hf download openai/clip-vit-large-patch14 \
  config.json model.safetensors \
  --revision 32bd64288804d66eefd0ccbe215aa642df71cc41 \
  --local-dir training/pretrained/clip-vit-large-patch14
```

Stažení Effort vah: https://github.com/YZY-stack/Effort-AIGI-Detection

Zkopírování na Metacentrum:

```bash
rsync -av --progress \
  external/DeepfakeBench/training/weights/effort_clip_L14_trainOn_FaceForensic.pth \
  xmachu05@skirit.metacentrum.cz:/auto/brno2/brno2/xmachu05/BIO/project/external/DeepfakeBench/training/weights/
```

```bash
exit
```

---

Interaktivní GPU job:

```bash
qsub -I \
  -l select=1:ncpus=4:mem=16gb:ngpus=1:gpu_mem=16gb:scratch_local=20gb \
  -l walltime=02:00:00
```

Aktivace prostředí:

```bash
module add mambaforge

mamba activate /storage/brno2/home/xmachu05/envs/deepfakebench

cd /auto/brno2/brno2/xmachu05/BIO/project/external/DeepfakeBench
```

Spuštění Effort:

```bash
python training/test.py \
  --detector_path training/config/detector/effort.yaml \
  --test_dataset DeepFakeFace \
  --weights_path training/weights/effort_clip_L14_trainOn_FaceForensic.pth
```

---

UCF setup:

```bash
cd /auto/brno2/brno2/xmachu05/BIO/project/external/DeepfakeBench
mkdir -p training/weights training/pretrained
```

Váhy UCF:

```bash
curl -fL --retry 3 \
  -o training/weights/ucf_best.pth \
  https://github.com/SCLBD/DeepfakeBench/releases/download/v1.0.1/ucf_best.pth
```

ImageNet backbone:

```bash
curl -fL --retry 3 \
  -o training/pretrained/xception-b5690688.pth \
  https://huggingface.co/ADPer/verity-weights/resolve/main/backbones/xception-b5690688.pth
```

Oprava řádku 263: `pred_dict = {'cls': out_sha, 'prob': prob_sha, 'feat': sha_feat}`

Spuštění:

```bash
python training/test.py \
  --detector_path training/config/detector/ucf.yaml \
  --test_dataset DeepFakeFace HiDF \
  --weights_path training/weights/ucf_best.pth
```

---

Prostředí GenD:

```bash
module add mambaforge

mamba create \
  -p /storage/brno2/home/xmachu05/envs/gend \
  python=3.12 pip -y

mamba activate /storage/brno2/home/xmachu05/envs/gend
```

Instalace závislostí:

```bash
mkdir -p "$SCRATCHDIR/tmp"
export TMPDIR="$SCRATCHDIR/tmp"

python -m pip install \
  torch==2.8.0 \
  torchvision==0.23.0 \
  transformers==4.56.2 \
  timm==1.0.20 \
  scikit-learn==1.6.1 \
  pillow==11.3.0
```

GPU job:

```bash
qsub -I \
  -l select=1:ncpus=4:mem=16gb:ngpus=1:gpu_mem=16gb:scratch_local=20gb \
  -l walltime=02:00:00
```

Spuštění:

```bash
cd /auto/brno2/brno2/xmachu05/BIO/project

python scripts/test_gend.py --test_dataset DeepFakeFace HiDF --model PE

python scripts/test_gend.py --test_dataset DeepFakeFace HiDF --model CLIP
```