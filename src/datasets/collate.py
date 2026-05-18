import torch
import torch.nn.functional as F


def collate_fn(dataset_items: list[dict]):
    """
    Collate and pad fields in the dataset items.
    Converts individual items into a batch.

    Args:
        dataset_items (list[dict]): list of objects from
            dataset.__getitem__.
    Returns:
        result_batch (dict[Tensor]): dict, containing batch-version
            of the tensors.
    """

    result_batch = {}

    maxlen = max(elem["data_object"].shape[-1] for elem in dataset_items)


    result_batch["data_object"] = torch.vstack(
        [
            F.pad(elem["data_object"], (0, maxlen - elem["data_object"].shape[-1]))
            for elem in dataset_items
        ]
    )
    result_batch["labels"] = torch.tensor([elem["labels"] for elem in dataset_items])

    return result_batch
