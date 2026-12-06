# Žmonių srautų stebėjimo ir spūsčių aptikimo prototipas

Kursinio darbo prototipas. Jis aptinka ir seka žmones vaizdo įraše, skaičiuoja linijos kirtimus ir žmones zonose, braižo šilumos žemėlapį ir įspėja, kai zonoje susidaro spūstis. Vaizdo kadrai ir veidai nesaugomi, į diską rašomi tik skaičiai.

## Failai

| Failas | Paskirtis | Reikalavimai |
|---|---|---|
| `main.py` | pagrindinis srautas: aptikimas, sekimas, linija, zonos, šilumos žemėlapis, langas, žurnalai | R1–R4, R7, R9, R10 |
| `alerts.py` | įspėjimo modulis: slenkstis, kartojimas, pabaiga | R5, R11 |
| `config.yaml` | zonos, linija, slenksčiai, modelis | R6, R8 |
| `evaluate.py` | priėmimo kriterijų skaičiavimas ir paleidimų palyginimas | R2, R3, R5, R10–R12 |
| `tools/pick_points.py` | koordinačių parinkimas spustelint ant kadro | R6 |
| `ground_truth/*.yaml` | rankinis žymėjimas testams | R2, R3, R5 |

## Įdiegimas (Windows, PowerShell)

```
cd C:\Users\artur\kursinis
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
```

Paskutinė komanda turi išvesti `True`.

## Paleidimas

1. Įdėk vaizdo įrašą į `videos/`.
2. Parink linijos ir zonų koordinates: `python tools/pick_points.py videos/video1.mp4` ir įrašyk jas į `config.yaml`.
3. Paleisk: `python main.py`. Norėdamas išeiti, spausk `q`.

Kiti variantai:

```
python main.py --model yolov8n.pt          # palyginimo modelis (R8)
python main.py --no-show                   # be lango, grynas FPS (R9)
python main.py --device cpu                # tik procesorius
python main.py --video 0                   # nešiojamo kompiuterio kamera
```

Rezultatai išsaugomi aplanke `results/<data>_<modelis>/`:

- `summary.json`: FPS, kirtimai, RAM;
- `zones.csv`: žmonių skaičius zonose kas sekundę;
- `events.csv`: įspėjimai ir jų vėlavimas;
- `heatmap.png`: šilumos žemėlapis ant sulieto fono.

## Testavimas

```
python evaluate.py results/<aplankas> --gt ground_truth/video1.yaml
python evaluate.py --compare results/*
```
