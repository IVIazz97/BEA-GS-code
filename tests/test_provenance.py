import json
from argparse import Namespace

import pytest

from beags.provenance import check_config, read_config, write_config
from scripts.aggregate import describe


def test_reuse_needs_equal_settings_and_inputs(tmp_path):
    args = Namespace(seed=0, masks=str(tmp_path / "masks"), weight=0.5)
    write_config(tmp_path, args, {"base": {"seed": 0}})
    config = read_config(tmp_path)
    check_config(config, vars(args), {"base": {"seed": 0}}, tmp_path)
    check_config(config, {"masks": tmp_path / "other" / ".." / "masks"}, None, tmp_path)
    with pytest.raises(ValueError, match="weight: 0.5 there, 1.0 now"):
        check_config(config, {**vars(args), "weight": 1.0}, {"base": {"seed": 0}}, tmp_path)
    with pytest.raises(ValueError, match="'base' was made again"):
        check_config(config, vars(args), {"base": {"seed": 1}}, tmp_path)


def test_unfinished_stage_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="not a finished stage"):
        read_config(tmp_path)


def result(seed=0, abs_grad=True, finetune=None, commit="a" * 40):
    def config(inputs, **own):
        return {**own, "git_commit": commit, "git_modified": False, "finished": "now", "inputs": inputs}
    base = config({}, seed=seed, abs_grad=abs_grad)
    model = config({"base": base}, seed=seed, k=2000)
    if finetune:
        model = config({"base": base, "prep": model}, seed=seed, **finetune)
    return json.loads(json.dumps({"config": config({"base": base, "model": model}, model="x")}))


def test_table_refuses_mixed_settings():
    ft = {"lambda_occ": 10}
    text = describe({"a": result(finetune=ft), "b": result(finetune=ft, commit="b" * 40)}, "full")
    assert "Seed 0, absolute" in text and "finetune aaaaaaa/bbbbbbb" in text
    for other in (result(seed=1, finetune=ft), result(abs_grad=False, finetune=ft), result(finetune={"lambda_occ": 0})):
        with pytest.raises(ValueError, match="differ in"):
            describe({"a": result(finetune=ft), "b": other}, "full")
    assert "finetune" not in describe({"a": result()}, "baseline")


def test_later_stages_render_with_the_near_plane_of_the_base(tmp_path):
    from beags.stages import default_pipeline
    write_config(tmp_path, Namespace(seed=0))
    assert default_pipeline(tmp_path).near_plane == 0.2
    write_config(tmp_path, Namespace(seed=0, near_plane=0.01))
    assert default_pipeline(tmp_path).near_plane == 0.01
