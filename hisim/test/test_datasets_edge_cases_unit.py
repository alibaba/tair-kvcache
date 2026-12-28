import json
from pathlib import Path

import pytest

from hisim.dataset.base_dataset import BaseDataset, GenericRequest, SimpleDataset
from hisim.dataset.dataset_args import DatasetArgs
from hisim.dataset.hisim_collection import HisimCollectionDataset
from hisim.dataset.prefix_cache import PrefixCacheDecorator
from hisim.dataset.random import IdenticalIDsDataset, RandomIDsDataset
from hisim.dataset.share_gpt import ShareGPTDataset


class _DummyTokenizer:
    vocab_size = 1000

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text.strip():
            return []
        return [len(w) for w in text.split()]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(str(i) for i in ids)


class _StubDataset(BaseDataset):
    def __init__(self, items: list[GenericRequest], args: DatasetArgs):
        super().__init__(None, args)
        self._items = items

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> GenericRequest:
        return self._items[index]


def _write_sharegpt(path: Path) -> None:
    long_text = " ".join(f"word{i}" for i in range(25))
    payload = [
        {
            "conversations": [
                {"from": "human", "value": "hi"},
                {"from": "gpt", "value": long_text},
            ]
        }
    ]
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_sharegpt_fix_size_does_not_hang_on_empty_input(tmp_path: Path):
    p = tmp_path / "sharegpt.json"
    _write_sharegpt(p)
    ds = ShareGPTDataset(
        _DummyTokenizer(),
        DatasetArgs(name="sample_sharegpt", filepath=str(p), num_prompts=2, min_input_len=4, max_input_len=4),
    )
    assert ds.fix_size([], 16) == []
    assert ds.fix_size([1, 2, 3], 0) == []
    assert ds.fix_size([1, 2, 3], 7) == [1, 2, 3, 1, 2, 3, 1]


def test_all_datasets_negative_index_and_bounds(tmp_path: Path):
    p = tmp_path / "sharegpt.json"
    _write_sharegpt(p)
    tok = _DummyTokenizer()

    sg = ShareGPTDataset(
        tok,
        DatasetArgs(name="sample_sharegpt", filepath=str(p), num_prompts=3, min_input_len=4, max_input_len=4),
    )
    assert sg[-1].input_length == 4
    with pytest.raises(IndexError):
        _ = sg[-4]

    rand_ds = RandomIDsDataset(tok, DatasetArgs(num_prompts=3, min_input_len=5, max_input_len=5))
    assert rand_ds[-1].input_length == 5
    with pytest.raises(IndexError):
        _ = rand_ds[-4]

    ident_ds = IdenticalIDsDataset(tok, DatasetArgs(num_prompts=3, min_input_len=6, max_input_len=6))
    assert ident_ds[-1].input_length == 6
    with pytest.raises(IndexError):
        _ = ident_ds[-4]

    simple = SimpleDataset(
        reqs=[
            GenericRequest(token_ids=[1, 2], input_length=2, output_length=1),
            GenericRequest(token_ids=[3, 4, 5], input_length=3, output_length=1),
        ]
    )
    assert simple[-1].input_length == 3
    with pytest.raises(IndexError):
        _ = simple[-3]


def test_prefix_cache_decorator_non_zero_slice_and_negative_index():
    args = DatasetArgs(prefix_hit_rate=0.5)
    items = [
        GenericRequest(token_ids=[1, 2, 3, 4], input_length=4, output_length=2),
        GenericRequest(token_ids=[5, 6, 7, 8], input_length=4, output_length=2),
        GenericRequest(token_ids=[9, 10, 11, 12], input_length=4, output_length=2),
    ]
    dec = PrefixCacheDecorator(_StubDataset(items, args))

    sliced = dec[1:3]
    assert len(sliced) == 2
    assert sliced[0].token_ids == [5, 6, 7, 8]
    assert sliced[1].token_ids == [5, 6, 9, 10]
    assert sliced[1].input_length == 4

    last = dec[-1]
    assert last.input_length == len(last.token_ids)
    with pytest.raises(IndexError):
        _ = dec[-4]


def test_hisim_collection_skips_blank_lines_and_supports_negative_index(tmp_path: Path):
    p = tmp_path / "trace.jsonl"
    p.write_text(
        '\n{"input_ids": [1, 2, 3], "output_length": 2, "created_time": 10.0}\n'
        '   \n'
        '{"input_ids": [4, 5], "output_length": 1, "created_time": 12.5}\n\n',
        encoding="utf-8",
    )
    ds = HisimCollectionDataset(None, DatasetArgs(filepath=str(p)))
    assert len(ds) == 2
    assert ds[0].custom_params["created_time"] == pytest.approx(0.0)
    assert ds[-1].custom_params["created_time"] == pytest.approx(2.5)
    with pytest.raises(IndexError):
        _ = ds[-3]
