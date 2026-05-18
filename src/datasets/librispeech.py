from tqdm.auto import tqdm

from src.datasets.base_dataset import BaseDataset
from src.utils.io_utils import ROOT_PATH, read_json, write_json

import torchaudio, torch, random


class LibriSpeechDataset(BaseDataset):
    def __init__(self, name, size, *args, **kwargs):
        self.name = name
        self.size = size

        data_path = ROOT_PATH / "data" / name
        index_path = data_path / "index.json"

        if index_path.exists():
            index = read_json(str(index_path))
        else:
            index = self._create_index(name)

        super().__init__(index, *args, **kwargs)

    def _create_index(self, name):
        data_path = ROOT_PATH / "data" / name
        flac_files = data_path.rglob("*.flac")

        index = []

        for audio_path in tqdm(flac_files):
            label = int(audio_path.stem.split("-")[0])
            index.append({"path": str(audio_path), "label": label})

        write_json(index, str(data_path / "index.json"))
        return index

    def load_object(self, path):
        waveform, _ = torchaudio.load(path)

        if self.name == "LibriSpeech/train-clean-100":
            if waveform.shape[-1] >= self.size:
                first = random.randint(0, waveform.shape[-1] - self.size)
                waveform = waveform[:, first : first + self.size]
            else:
                pad_size = self.size - waveform.shape[-1]
                pad_value = waveform[:, -1:].repeat(1, pad_size)
                waveform = torch.cat([waveform, pad_value], dim=-1)

        return waveform
