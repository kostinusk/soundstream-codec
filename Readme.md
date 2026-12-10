# SoundStream HW4

Короткий проект для обучения и инференса нейросетевого аудиокодека SoundStream на датасете LibriSpeech.

## Установка

```
!git clone https://github.com/kostinusk/soundstream-codec.git
!cd soundstream-codec
!pip install -r requirements.txt
```

## Установка датасета

```
!mkdir -p data

from torchaudio.datasets import LIBRISPEECH

LIBRISPEECH("data", url="train-clean-100", download=True)
LIBRISPEECH("data", url="test-clean", download=True)
```

## Обучение

пример запуска:

```
!python3 train.py writer=offline trainer.device=cuda trainer.override=True +datasets.test.limit=100
```

пример инференса:

```
!python3 inference.py model=soundstream metrics=codec inferencer.from_pretrained=saved/<run_name>/model_best.pth
```

Для обучения с Comet нужно добавить .env файл формата
```
COMET_API_KEY=<YOUR_API_FROM_COMET>
```
## Скачать готовый чекпоинт

```
from huggingface_hub import hf_hub_download

hf_hub_download(
    repo_id="kostyanbtw/soundstream-v4",
    filename="model_best.pth",
    local_dir="<YOUR_LOCAL_DIR>", 
)

```

## Demo

В корне проекта лежит файл demo.ipynb. Он скачивает и запускает инференс на моем лучшем чекпоинте на всем тесте. Показывает на скачанном аудио качество реконструкции. Сделан под запуск на T4 Colab




