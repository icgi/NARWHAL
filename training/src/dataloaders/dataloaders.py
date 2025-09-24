from torch.utils.data import Dataset, DataLoader
import random
import torch
from pathlib import Path
from typing import List, Dict, Union, Tuple
import json
from PIL import Image
import numpy as np
from tqdm import tqdm
import h5py
from src.conf.schema import AppCfg
from src.dataloaders.data_utils import (
    get_counts,
    get_site_extraction_method_and_text,
    print_info,
    is_good_datapoint,
    get_vocabulary,
    sample_bag,
    get_sorted_word_map,
)
from torchvision import transforms
from PIL import PngImagePlugin
from src.dataloaders.tokenization import tokenizer


LARGE_ENOUGH_NUMBER = 1000
PngImagePlugin.MAX_TEXT_CHUNK = LARGE_ENOUGH_NUMBER * (1024**2)


class RegDataset(Dataset):
    def __init__(
        self,
        data_paths: List[Path],
        labels: List[Dict[str, str]],
        site_map: Dict[str, int],
        extraction_map: Dict[str, int],
        augment: bool,
        vocabulary: Dict[str, int],
        max_bag_size: int | None,
        disable_TQDM: bool,
    ):
        super().__init__()

        site_map = get_sorted_word_map(site_map)
        extraction_map = get_sorted_word_map(extraction_map)
        # TODO: This is already sorted, so no need to do it here
        # It follows special rules (+3 due to pad/sos/eos)
        # vocabulary = get_sorted_word_map(vocabulary)

        self.site_map = site_map
        self.extraction_map = extraction_map
        self.max_bag_size = max_bag_size
        self.datapoints = {}
        self.labels = {}
        self.ids = {}
        self.lens = []
        self.suffix = data_paths[0].suffix
        self.data_paths = data_paths
        for i, (data_path, label) in tqdm(
            enumerate(zip(self.data_paths, labels)),
            desc="Reading datapoints",
            leave=False,
            total=len(data_paths),
            dynamic_ncols=True,
            disable=disable_TQDM,
        ):
            self.datapoints[i] = self.get_datapoint(i)
            self.ids[i] = data_path.stem
            self.labels[i] = label

        self.vocabulary = vocabulary
        self.text_labels = {}
        self.max_seq_len = (
            max(len(tokenizer(label["text"])) for label in self.labels.values())
        ) + 2  # +2 for <SOS> and <EOS>

        for idx, label in self.labels.items():
            text_labels = [self.vocabulary["<SOS>"]]
            words = tokenizer(label["text"])
            for word in words:
                if word not in self.vocabulary:
                    raise ValueError(
                        f"Word '{word}' not found in vocabulary. Available words: {list(self.vocabulary.keys())}"
                    )
                text_labels.append(self.vocabulary[word])
            text_labels.append(self.vocabulary["<EOS>"])
            self.text_labels[idx] = self.pad_sequence(text_labels, self.max_seq_len)

        self.data_mean = torch.tensor([0.9505, 0.9375, 0.9510]).reshape(3, 1, 1)
        self.data_std = torch.tensor([0.0762, 0.1088, 0.0727]).reshape(3, 1, 1)

        # Use imagenet mean and std for normalization
        if augment and self.suffix == ".png":
            self.augment = transforms.Compose(
                [
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomVerticalFlip(),
                    transforms.ColorJitter(
                        brightness=0.2, contrast=0.2, saturation=0.2
                    ),
                ]
            )
        else:
            self.augment = None

    def pad_sequence(self, seq: List[int], max_len: int):
        if len(seq) < max_len:
            seq = seq + [self.vocabulary["<PAD>"]] * (max_len - len(seq))
        assert len(seq) == max_len, f"Sequence length mismatch: {len(seq)} != {max_len}"
        return seq

    def read_image(self, img_path: Path):
        with Image.open(img_path) as img:
            img = (
                torch.from_numpy(np.array(img)).permute(2, 0, 1).to(torch.float32) / 256
            )
        return img

    def read_features(self, h5_file: Path):
        with h5py.File(h5_file, "r") as f:
            # Get the list of keys (image IDs)
            embedding = f["features"][:]
            embedding = torch.from_numpy(embedding)
        return embedding

    def get_datapoint(self, idx):
        if idx not in self.datapoints:
            if self.suffix == ".h5":
                self.datapoints[idx] = self.read_features(self.data_paths[idx])
            elif self.suffix == ".png":
                self.datapoints[idx] = self.read_image(self.data_paths[idx])
            else:
                raise ValueError(
                    f"Unsupported file type: {self.data_paths[idx].suffix}"
                )
        return self.datapoints[idx]

    def __len__(self):
        return len(self.data_paths)

    def __getitem__(self, index):
        site = torch.tensor(self.site_map[self.labels[index]["site"]])
        extraction = torch.tensor(
            self.extraction_map[self.labels[index]["extraction_method"]]
        )
        datapoint = self.get_datapoint(index)
        datapoint = self.process_datapoint(datapoint)
        size = 0
        if self.suffix == ".h5":
            if not self.max_bag_size or len(datapoint.shape) == 1:
                size = datapoint.shape[0]
            else:
                datapoint, size = sample_bag(datapoint, self.max_bag_size)
        return (
            datapoint,
            size,
            site,
            extraction,
            torch.tensor(self.text_labels[index]),
            self.ids[index],
        )

    def process_datapoint(self, datapoint: torch.Tensor):
        if self.suffix == ".png":
            if self.augment is not None:
                datapoint = self.augment(datapoint)
            datapoint = datapoint.sub(self.data_mean).div(self.data_std)
        return datapoint


def get_dataloaders(
    config: AppCfg, augment_train: bool
) -> Tuple[DataLoader, DataLoader]:
    if config.training.bag_size is None:
        assert (
            config.training.batch_size == 1
        ), f"Batch size must be 1 if max_bag_size is None, got {config.training.batch_size}"
    with open(config.data.train_json_path, "r") as f:
        label_list = json.load(f)

    label_dict = {}

    site_count, extraction_count = get_counts(label_list)
    word_to_idx = get_vocabulary(label_list, config)
    if config.other.verbose:
        print_info(label_list)
        print(f"Starting with {len(label_list)} elements")
    num_skipped = 0
    reason_skipped = {}
    for elem in label_list:
        if config.data.data_suffix == ".png":
            id = elem["id"].replace(".tiff", "_thumbnail_0000.png")
        elif config.data.data_suffix == ".h5":
            id = elem["id"].replace(".tiff", config.data.data_suffix)
        else:
            raise ValueError(f"Unsupported data suffix: {config.data.data_suffix}")
        site, extraction_method, text = get_site_extraction_method_and_text(
            elem["report"]
        )
        good_datapoint, reason = is_good_datapoint(
            id,
            site,
            extraction_method,
            site_count,
            extraction_count,
            config,
        )
        if not good_datapoint:
            num_skipped += 1
            if reason not in reason_skipped:
                reason_skipped[reason] = 0
            reason_skipped[reason] += 1
            continue

        label_dict[id] = {
            "site": site,
            "extraction_method": extraction_method,
            "text": text,
        }

    if config.other.verbose:
        print(f"Skipped {num_skipped} datapoints")
        for reason, count in reason_skipped.items():
            print(f"\tReason: {reason}, Count: {count}")
        print(f"Running with a total of {len(label_dict)} elements")
    if len(label_dict) == 0:
        raise ValueError(
            "No valid datapoints found. Check your label file and data path."
        )

    datapoints = []
    labels = []
    for datapoint, label in label_dict.items():
        path = Path(config.data.train_data_path) / datapoint
        if not path.exists():
            # This is guaranteed to exist per "is_good_datapoint" check
            path = Path(config.data.train_data_path) / Path(datapoint).stem / datapoint
        datapoints.append(path)
        labels.append(label)
    # TODO: This is sketchy, fix it by not deleting things from the count
    for site in list(site_count.keys()):
        if site_count[site] < config.data.site_count_threshold:
            del site_count[site]
    for extraction in list(extraction_count.keys()):
        if extraction_count[extraction] < config.data.extraction_count_threshold:
            del extraction_count[extraction]
    site_map = {label: i for i, label in enumerate(set(site_count.keys()))}
    extraction_map = {label: i for i, label in enumerate(set(extraction_count.keys()))}

    train_partition_size = int(len(label_dict) * config.training.train_data_part)

    lst = list(zip(datapoints, labels))
    random.seed(config.training.seed)
    random.shuffle(lst)
    datapoints, labels = zip(*lst)
    datapoints, labels = list(datapoints), list(labels)

    max_num_datapoints = config.data.max_num_datapoints
    if config.training.train_data_part == 1:
        train_datapoints = datapoints[:max_num_datapoints]
        train_labels = labels[:max_num_datapoints]
        test_datapoints = datapoints[:100][:max_num_datapoints]
        test_labels = labels[:100][:max_num_datapoints]
    else:
        train_datapoints = datapoints[:train_partition_size][:max_num_datapoints]
        train_labels = labels[:train_partition_size][:max_num_datapoints]

        test_datapoints = datapoints[train_partition_size:][:max_num_datapoints]
        test_labels = labels[train_partition_size:][:max_num_datapoints]

    train_dataset = RegDataset(
        train_datapoints,
        train_labels,
        site_map,
        extraction_map,
        augment=augment_train,
        vocabulary=word_to_idx,
        max_bag_size=config.training.bag_size,
        disable_TQDM=config.other.disable_TQDM,
    )

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        num_workers=config.dataloader.num_workers,
        persistent_workers=True,
        shuffle=True,
        drop_last=config.dataloader.drop_last,
        pin_memory=config.dataloader.pin_memory,
        pin_memory_device=(
            str(config.model.train_device) if config.dataloader.pin_memory else ""
        ),
        prefetch_factor=2,
    )

    test_dataset = RegDataset(
        test_datapoints,
        test_labels,
        site_map,
        extraction_map,
        augment=False,
        vocabulary=word_to_idx,
        max_bag_size=None,
        disable_TQDM=config.other.disable_TQDM,
    )

    test_dataloader = DataLoader(
        test_dataset,
        batch_size=(
            1  # config.training.batch_size * 4 if config.training.batch_size != 1 else 1
        ),  # Woops!
        num_workers=config.dataloader.num_workers,
        persistent_workers=True,
        pin_memory=config.dataloader.pin_memory,
        pin_memory_device=(
            str(config.model.train_device) if config.dataloader.pin_memory else ""
        ),
        prefetch_factor=2,
        drop_last=False,  # Oops
    )

    return train_dataloader, test_dataloader
