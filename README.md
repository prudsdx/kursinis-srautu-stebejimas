# Masinio žmonių srautų stebėjimo ir spūsčių anomalijų aptikimo prototipas

Kursinio darbo prototipas (Kauno kolegija). Jis apdoroja vaizdo įrašą arba kameros vaizdą ir:

- aptinka bei seka žmones (YOLO26n + ByteTrack);
- skaičiuoja linijos kirtimus abiem kryptimis;
- skaičiuoja žmones zonose;
- braižo judėjimo intensyvumo šilumos žemėlapį;
- įspėja apie spūstį: zonoje daugiau žmonių nei slenkstis IR jie beveik stovi. Įspėjimas kartojamas, kol spūstis išlieka.

Vaizdo kadrai, veidai ir sekimo ID į diską nerašomi, išsaugomi tik skaičiai.

## Failai

| Failas | Paskirtis |
|---|---|
| `main.py` | pagrindinis srautas: aptikimas, sekimas, linija, zonos, greitis, žemėlapis, įspėjimai, žurnalai |
| `alerts.py` | įspėjimo modulis (mediana, greičio sąlyga, START / REPEAT / END) |
| `heatmap.py` | judėjimo šilumos žemėlapis |
| `evaluate.py` | priėmimo kriterijų skaičiavimas pagal rankinį žymėjimą, paleidimų palyginimas |
| `config.yaml`, `config_video2.yaml` | nustatymai dviem testiniams įrašams |
| `trackers/bytetrack_kursinis.yaml` | išbandytas alternatyvus ByteTrack nustatymas |
| `ground_truth/*.yaml` | rankinis žymėjimas (linijos kirtimai, žmonės zonose, spūsčių intervalai) |
| `tools/pick_points.py` | linijos ir zonų parinkimas spustelint ant kadro |
| `tools/export_frames.py` | kadrai su zonomis rankiniam skaičiavimui |
| `tools/convert_video.py` | vaizdo sumažinimas (pvz., 4K 60 FPS → 1080p 30 FPS) |
| `tools/render_heatmap.py` | šilumos žemėlapio perpiešimas iš išsaugotų skaičių |

## Įdiegimas (Windows)

Reikia Python 3.11 ar naujesnio ir NVIDIA GPU su CUDA (veikia ir su CPU, bet ~5 kartus lėčiau).

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
```

## Testiniai vaizdo įrašai

Vaizdo įrašai į saugyklą nekeliami. Naudoti du nemokami Pexels įrašai:

- `videos/video1.mp4`: pėsčiųjų perėja Honkonge, 1080×1920, ~59 s (spūstis prie šviesoforo);
- `videos/video2.mp4`: perėja Lisabonoje, 4K. Sumažinamas komanda
  `python tools/convert_video.py videos/video2.mp4 videos/video2_1080p.mp4`.

## Paleidimas

```
python main.py                                   # video1 su operatoriaus langu
python main.py --no-show                         # be lango (tikslus FPS)
python main.py --config config_video2.yaml --no-show
python main.py --no-show --model yolov8n.pt      # palyginimo modelis
python main.py --no-show --device cpu            # tik procesorius
python main.py --video 0                         # nešiojamo kompiuterio kamera
```

Rezultatai išsaugomi aplanke `results/<data>_<modelis>/`:

- `summary.json`: FPS, kirtimai, RAM;
- `zones.csv`: žmonių skaičius ir greitis zonose kas sekundę;
- `events.csv`: įspėjimai ir jų vėlavimas;
- `heatmap.png`: šilumos žemėlapis ant sulieto fono.

## Vertinimas

```
python evaluate.py results/<aplankas> --gt ground_truth/video1.yaml
python evaluate.py --compare results/*
```

## Galutiniai nustatymai

YOLO26n, įvestis 1920 px, FP16, conf 0,25, Ultralytics `bytetrack.yaml`, linijos kirtimas po 5 kadrų, slenkstis 10 žmonių, greičio riba 0,15 kūno aukščio/s, mediana 1 s.

## Licencijos

Ultralytics – AGPL-3.0 (tinka mokymosi darbui; realiam diegimui reikėtų Enterprise licencijos). Supervision – MIT.
