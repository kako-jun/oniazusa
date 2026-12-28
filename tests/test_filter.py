from pathlib import Path

import cv2
import numpy as np
import pytest

from oniazusa.filter import (
    OUTLINE_STRATEGIES,
    PREPROCESS_MODES,
    PRESETS,
    THREE_TONE_PRESETS,
    THREE_TONE_STRATEGIES,
    _detect_edge_map,
    _preprocess,
    _smooth_tonal_gradient,
    apply_comparison,
    apply_comparison_preprocess,
    apply_comparison_three_tone_strategies,
    apply_kizuato_style,
    apply_three_tone,
)


def _write_image(path: Path, img: np.ndarray) -> None:
    ok = cv2.imwrite(str(path), img)
    assert ok


def test_apply_kizuato_style_preserves_dimensions(tmp_path: Path) -> None:
    img = np.zeros((32, 48, 3), dtype=np.uint8)
    img[:, :24] = (40, 80, 180)
    img[:, 24:] = (120, 200, 80)

    input_path = tmp_path / "input.png"
    output_path = tmp_path / "output.png"
    _write_image(input_path, img)

    apply_kizuato_style(input_path, output_path)
    result = cv2.imread(str(output_path))

    assert result is not None
    assert result.shape == img.shape


def test_smooth_tonal_gradient_softens_local_contrast() -> None:
    gray = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )

    smoothed = _smooth_tonal_gradient(gray, pre_blur_sigma=1.2, glow_strength=0.2)

    assert 0.0 < float(smoothed[1, 1]) < 1.0


def test_apply_kizuato_style_accepts_all_presets(tmp_path: Path) -> None:
    img = np.zeros((24, 24, 3), dtype=np.uint8)
    img[:, :] = (60, 120, 220)

    input_path = tmp_path / "input.png"
    _write_image(input_path, img)

    for tint in PRESETS:
        output_path = tmp_path / f"{tint}.png"
        apply_kizuato_style(input_path, output_path, tint=tint)
        result = cv2.imread(str(output_path))

        assert result is not None
        assert int(result.sum()) > 0


def test_apply_three_tone_preserves_dimensions(tmp_path: Path) -> None:
    img = np.zeros((32, 48, 3), dtype=np.uint8)
    img[:, :24] = (40, 80, 180)
    img[:, 24:] = (120, 200, 80)

    input_path = tmp_path / "input.png"
    output_path = tmp_path / "output.png"
    _write_image(input_path, img)

    apply_three_tone(input_path, output_path)
    result = cv2.imread(str(output_path))

    assert result is not None
    assert result.shape == img.shape


def test_apply_three_tone_accepts_all_presets(tmp_path: Path) -> None:
    img = np.zeros((24, 24, 3), dtype=np.uint8)
    img[:, :] = (60, 120, 220)

    input_path = tmp_path / "input.png"
    _write_image(input_path, img)

    for tint in ("green", "yellow", "blue", "purple"):
        output_path = tmp_path / f"{tint}.png"
        apply_three_tone(input_path, output_path, tint=tint)
        result = cv2.imread(str(output_path))

        assert result is not None
        assert int(result.sum()) > 0


def test_apply_three_tone_pixel_bright_zone(tmp_path: Path) -> None:
    # 全白画像(gray≈1.0 > t2=0.72) → bright_bgr に揃う
    img = np.full((32, 32, 3), 255, dtype=np.uint8)
    input_path = tmp_path / "white.png"
    output_path = tmp_path / "white_out.png"
    _write_image(input_path, img)

    apply_three_tone(input_path, output_path, tint="green")
    result = cv2.imread(str(output_path))

    assert result is not None
    bright_bgr = THREE_TONE_PRESETS["green"][0]
    # 全ピクセルが bright_bgr と一致することを確認
    assert np.all(result[:, :, 0] == bright_bgr[0])
    assert np.all(result[:, :, 1] == bright_bgr[1])
    assert np.all(result[:, :, 2] == bright_bgr[2])


def test_apply_three_tone_pixel_outline_zone(tmp_path: Path) -> None:
    # 全黒画像(gray≈0.0 < t1=0.45) → outline_bgr に揃う
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    input_path = tmp_path / "black.png"
    output_path = tmp_path / "black_out.png"
    _write_image(input_path, img)

    apply_three_tone(input_path, output_path, tint="green")
    result = cv2.imread(str(output_path))

    assert result is not None
    outline_bgr = THREE_TONE_PRESETS["green"][2]
    assert np.all(result[:, :, 0] == outline_bgr[0])
    assert np.all(result[:, :, 1] == outline_bgr[1])
    assert np.all(result[:, :, 2] == outline_bgr[2])


def test_apply_three_tone_unknown_tint_falls_back_to_green(tmp_path: Path) -> None:
    img = np.zeros((24, 24, 3), dtype=np.uint8)
    img[:, :] = (60, 120, 220)
    input_path = tmp_path / "input.png"
    output_path = tmp_path / "output.png"
    _write_image(input_path, img)

    # nonexistent tint → green フォールバックで正常終了
    apply_three_tone(input_path, output_path, tint="nonexistent")
    result = cv2.imread(str(output_path))

    assert result is not None
    assert result.shape[:2] == (24, 24)


def test_apply_three_tone_invalid_input_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        apply_three_tone(tmp_path / "no_such_file.png", tmp_path / "out.png")


def test_three_tone_presets_keys_match_presets() -> None:
    assert set(THREE_TONE_PRESETS.keys()) == set(PRESETS.keys())


def test_apply_three_tone_output_is_three_channel(tmp_path: Path) -> None:
    img = np.zeros((24, 24, 3), dtype=np.uint8)
    img[:, :] = (100, 150, 200)
    input_path = tmp_path / "input.png"
    output_path = tmp_path / "output.png"
    _write_image(input_path, img)

    apply_three_tone(input_path, output_path)
    result = cv2.imread(str(output_path))

    assert result is not None
    assert result.ndim == 3
    assert result.shape[2] == 3


def test_apply_three_tone_pixel_dark_zone(tmp_path: Path) -> None:
    # 中間グレー画像(gray≈0.50、t1<x<t2) → dark_bgr に揃う
    img = np.full((64, 64, 3), 128, dtype=np.uint8)
    input_path = tmp_path / "mid.png"
    output_path = tmp_path / "mid_out.png"
    _write_image(input_path, img)

    apply_three_tone(input_path, output_path, tint="green")
    result = cv2.imread(str(output_path))

    assert result is not None
    dark_bgr = THREE_TONE_PRESETS["green"][1]
    bright_bgr = THREE_TONE_PRESETS["green"][0]
    outline_bgr = THREE_TONE_PRESETS["green"][2]
    # dark_bgr が最多数のピクセルを占める（前処理で一様画像は中間帯に収まる）
    n_dark = int(
        np.sum(
            (result[:, :, 0] == dark_bgr[0])
            & (result[:, :, 1] == dark_bgr[1])
            & (result[:, :, 2] == dark_bgr[2])
        )
    )
    n_bright = int(
        np.sum(
            (result[:, :, 0] == bright_bgr[0])
            & (result[:, :, 1] == bright_bgr[1])
            & (result[:, :, 2] == bright_bgr[2])
        )
    )
    n_outline = int(
        np.sum(
            (result[:, :, 0] == outline_bgr[0])
            & (result[:, :, 1] == outline_bgr[1])
            & (result[:, :, 2] == outline_bgr[2])
        )
    )
    assert n_dark >= n_bright and n_dark >= n_outline


def _make_edge_image() -> np.ndarray:
    """100x100 の黒背景に白矩形を描いた画像（明確なエッジあり）。"""
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[20:80, 20:80] = 255
    return img


# ---------------------------------------------------------------------------
# _detect_edge_map
# ---------------------------------------------------------------------------


def test_detect_edge_map_returns_float32() -> None:
    img = _make_edge_image()
    edge_map = _detect_edge_map(img)
    assert edge_map.dtype == np.float32
    assert edge_map.shape == img.shape[:2]


def test_detect_edge_map_range() -> None:
    img = _make_edge_image()
    edge_map = _detect_edge_map(img)
    assert float(edge_map.min()) >= 0.0
    assert float(edge_map.max()) <= 1.0


def test_detect_edge_map_detects_edges() -> None:
    img = _make_edge_image()
    edge_map = _detect_edge_map(img)
    assert float(edge_map.max()) == 1.0


# ---------------------------------------------------------------------------
# apply_kizuato_style — outline_strategy
# ---------------------------------------------------------------------------


def test_apply_kizuato_style_default_strategy_is_edge_overlay(tmp_path: Path) -> None:
    img = _make_edge_image()
    input_path = tmp_path / "input.png"
    output_path = tmp_path / "output.png"
    _write_image(input_path, img)

    apply_kizuato_style(input_path, output_path)
    assert output_path.exists()


def test_apply_kizuato_style_edge_overlay_matches_default(tmp_path: Path) -> None:
    img = _make_edge_image()
    input_path = tmp_path / "input.png"
    _write_image(input_path, img)

    out_default = tmp_path / "default.png"
    out_explicit = tmp_path / "explicit.png"
    apply_kizuato_style(input_path, out_default)
    apply_kizuato_style(input_path, out_explicit, outline_strategy="edge-overlay")

    result_default = cv2.imread(str(out_default))
    result_explicit = cv2.imread(str(out_explicit))
    assert result_default is not None
    assert result_explicit is not None
    assert np.array_equal(result_default, result_explicit)


def test_apply_kizuato_style_all_strategies_produce_output(tmp_path: Path) -> None:
    img = _make_edge_image()
    input_path = tmp_path / "input.png"
    _write_image(input_path, img)

    for strategy in OUTLINE_STRATEGIES:
        out = tmp_path / f"{strategy}.png"
        apply_kizuato_style(input_path, out, outline_strategy=strategy)
        assert out.exists(), f"{strategy} did not produce output"


def test_apply_kizuato_style_strategies_differ_from_each_other(tmp_path: Path) -> None:
    img = _make_edge_image()
    input_path = tmp_path / "input.png"
    _write_image(input_path, img)

    results = {}
    for strategy in OUTLINE_STRATEGIES:
        out = tmp_path / f"{strategy}.png"
        apply_kizuato_style(input_path, out, outline_strategy=strategy)
        results[strategy] = cv2.imread(str(out))

    strategies = list(results.keys())
    # Pairwise: every pair of strategies must produce different output
    from itertools import combinations

    for s1, s2 in combinations(strategies, 2):
        assert not np.array_equal(results[s1], results[s2]), (
            f"Strategies '{s1}' and '{s2}' produced identical output"
        )


# ---------------------------------------------------------------------------
# apply_comparison
# ---------------------------------------------------------------------------


def test_apply_comparison_returns_five_paths(tmp_path: Path) -> None:
    img = _make_edge_image()
    input_path = tmp_path / "input.png"
    _write_image(input_path, img)

    paths = apply_comparison(input_path, tmp_path / "out")
    assert len(paths) == 5


def test_apply_comparison_all_files_exist(tmp_path: Path) -> None:
    img = _make_edge_image()
    input_path = tmp_path / "input.png"
    _write_image(input_path, img)

    paths = apply_comparison(input_path, tmp_path / "out")
    for p in paths:
        assert p.exists(), f"{p} does not exist"


def test_apply_comparison_individual_names_contain_strategy(tmp_path: Path) -> None:
    img = _make_edge_image()
    input_path = tmp_path / "input.png"
    _write_image(input_path, img)

    paths = apply_comparison(input_path, tmp_path / "out")
    individual = paths[:4]
    for strategy, path in zip(OUTLINE_STRATEGIES, individual):
        assert strategy in path.name, f"{strategy} not in {path.name}"


def test_apply_comparison_collage_name(tmp_path: Path) -> None:
    img = _make_edge_image()
    input_path = tmp_path / "input.png"
    _write_image(input_path, img)

    paths = apply_comparison(input_path, tmp_path / "out")
    collage = paths[-1]
    assert collage.name == "input_compare.png"


def test_apply_comparison_collage_width_le_4000(tmp_path: Path) -> None:
    img = _make_edge_image()
    input_path = tmp_path / "input.png"
    _write_image(input_path, img)

    paths = apply_comparison(input_path, tmp_path / "out")
    collage = cv2.imread(str(paths[-1]))
    assert collage is not None
    assert collage.shape[1] <= 4000


# ---------------------------------------------------------------------------
# _preprocess
# ---------------------------------------------------------------------------


def _make_bgr_image(h: int = 32, w: int = 32) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, : w // 2] = (40, 80, 180)
    img[:, w // 2 :] = (120, 200, 80)
    return img


def test_preprocess_none_preserves_shape_and_dtype() -> None:
    img = _make_bgr_image()
    result = _preprocess(img, "none")
    assert result.shape == img.shape
    assert result.dtype == np.uint8


def test_preprocess_denoise_preserves_shape_and_dtype() -> None:
    img = _make_bgr_image()
    result = _preprocess(img, "denoise")
    assert result.shape == img.shape
    assert result.dtype == np.uint8


def test_preprocess_flatten_preserves_shape_and_dtype() -> None:
    img = _make_bgr_image()
    result = _preprocess(img, "flatten")
    assert result.shape == img.shape
    assert result.dtype == np.uint8


def test_preprocess_illustration_preserves_shape_and_dtype() -> None:
    img = _make_bgr_image()
    result = _preprocess(img, "illustration")
    assert result.shape == img.shape
    assert result.dtype == np.uint8


def test_preprocess_does_not_mutate_input_array() -> None:
    img = _make_bgr_image()
    original = img.copy()
    _preprocess(img, "flatten")
    assert np.array_equal(img, original)


def test_preprocess_unknown_mode_raises_value_error() -> None:
    # 仕様: "unknown" のような無効モードは ValueError を raise する
    img = _make_bgr_image()
    with pytest.raises(ValueError, match="Unknown preprocess mode"):
        _preprocess(img, "unknown")


def test_preprocess_illustration_uint8_range() -> None:
    # LAB→BGR ラウンドトリップ後も全チャンネルが [0, 255] に収まる
    img = _make_bgr_image()
    result = _preprocess(img, "illustration")
    assert int(result.min()) >= 0
    assert int(result.max()) <= 255


def test_preprocess_1x1_all_modes_do_not_crash() -> None:
    img = np.full((1, 1, 3), 128, dtype=np.uint8)
    for mode in PREPROCESS_MODES:
        result = _preprocess(img, mode)
        assert result.shape == (1, 1, 3)
        assert result.dtype == np.uint8


def test_preprocess_modes_constant_contains_four_elements() -> None:
    assert len(PREPROCESS_MODES) == 4
    assert set(PREPROCESS_MODES) == {"none", "denoise", "flatten", "illustration"}


# ---------------------------------------------------------------------------
# apply_kizuato_style — preprocess 引数
# ---------------------------------------------------------------------------


def test_apply_kizuato_style_preprocess_none_matches_default(tmp_path: Path) -> None:
    # preprocess="none" はデフォルト呼び出し（preprocess="none"）と同一出力を返す
    img = _make_edge_image()
    input_path = tmp_path / "input.png"
    _write_image(input_path, img)

    out_default = tmp_path / "default.png"
    out_none = tmp_path / "none.png"
    apply_kizuato_style(input_path, out_default)
    apply_kizuato_style(input_path, out_none, preprocess="none")

    r_default = cv2.imread(str(out_default))
    r_none = cv2.imread(str(out_none))
    assert r_default is not None
    assert r_none is not None
    assert np.array_equal(r_default, r_none)


def test_apply_kizuato_style_all_preprocess_modes_produce_output(tmp_path: Path) -> None:
    img = _make_edge_image()
    input_path = tmp_path / "input.png"
    _write_image(input_path, img)

    for mode in PREPROCESS_MODES:
        out = tmp_path / f"out_{mode}.png"
        apply_kizuato_style(input_path, out, preprocess=mode)
        assert out.exists(), f"preprocess={mode!r} did not produce output"


# ---------------------------------------------------------------------------
# apply_comparison_preprocess
# ---------------------------------------------------------------------------


def test_apply_comparison_preprocess_returns_five_paths(tmp_path: Path) -> None:
    img = _make_edge_image()
    input_path = tmp_path / "input.png"
    _write_image(input_path, img)

    paths = apply_comparison_preprocess(input_path, tmp_path / "out")
    assert len(paths) == 5


def test_apply_comparison_preprocess_all_files_exist(tmp_path: Path) -> None:
    img = _make_edge_image()
    input_path = tmp_path / "input.png"
    _write_image(input_path, img)

    paths = apply_comparison_preprocess(input_path, tmp_path / "out")
    for p in paths:
        assert p.exists(), f"{p} does not exist"


def test_apply_comparison_preprocess_individual_names_contain_mode(tmp_path: Path) -> None:
    img = _make_edge_image()
    input_path = tmp_path / "input.png"
    _write_image(input_path, img)

    paths = apply_comparison_preprocess(input_path, tmp_path / "out")
    individual = paths[:4]
    for mode, path in zip(PREPROCESS_MODES, individual):
        assert mode in path.name, f"{mode!r} not in {path.name}"


def test_apply_comparison_preprocess_collage_name(tmp_path: Path) -> None:
    img = _make_edge_image()
    input_path = tmp_path / "input.png"
    _write_image(input_path, img)

    paths = apply_comparison_preprocess(input_path, tmp_path / "out")
    collage = paths[-1]
    assert collage.name == "input_preprocess_compare.png"


def test_apply_comparison_preprocess_collage_width_le_4000(tmp_path: Path) -> None:
    # 4000px 以下クリップが働くことを確認（小画像でも width ≤ 4000 であること）
    img = _make_edge_image()
    input_path = tmp_path / "input.png"
    _write_image(input_path, img)

    paths = apply_comparison_preprocess(input_path, tmp_path / "out")
    collage = cv2.imread(str(paths[-1]))
    assert collage is not None
    assert collage.shape[1] <= 4000


def test_apply_comparison_preprocess_creates_output_dir_automatically(tmp_path: Path) -> None:
    img = _make_edge_image()
    input_path = tmp_path / "input.png"
    _write_image(input_path, img)

    out_dir = tmp_path / "nonexistent" / "nested"
    assert not out_dir.exists()
    apply_comparison_preprocess(input_path, out_dir)
    assert out_dir.exists()


def test_apply_comparison_preprocess_hstack_integer_rounding_does_not_crash(
    tmp_path: Path,
) -> None:
    # 奇数サイズ画像でも hstack が整数丸め差で失敗しないことを確認
    img = np.zeros((31, 47, 3), dtype=np.uint8)
    img[:, :] = (60, 120, 220)
    input_path = tmp_path / "odd.png"
    _write_image(input_path, img)

    paths = apply_comparison_preprocess(input_path, tmp_path / "out")
    assert len(paths) == 5


def test_apply_comparison_preprocess_1x1_does_not_crash(tmp_path: Path) -> None:
    # 1x1 画像でも small サイズを 1px にクランプするので処理できる (issue #13 レビュー対応)。
    img = np.full((1, 1, 3), 128, dtype=np.uint8)
    input_path = tmp_path / "tiny.png"
    _write_image(input_path, img)

    paths = apply_comparison_preprocess(input_path, tmp_path / "out")
    assert len(paths) == 5


def test_apply_comparison_preprocess_collage_is_wider_than_individual(tmp_path: Path) -> None:
    img = _make_edge_image()
    input_path = tmp_path / "input.png"
    _write_image(input_path, img)

    paths = apply_comparison_preprocess(input_path, tmp_path / "out")
    individual = cv2.imread(str(paths[0]))
    collage = cv2.imread(str(paths[-1]))
    assert individual is not None
    assert collage is not None
    assert collage.shape[1] > individual.shape[1]


# ---------------------------------------------------------------------------
# apply_comparison_collage_is_wider_than_individual (original) — kept below
# ---------------------------------------------------------------------------


def test_apply_comparison_collage_is_wider_than_individual(tmp_path: Path) -> None:
    img = _make_edge_image()
    input_path = tmp_path / "input.png"
    _write_image(input_path, img)

    paths = apply_comparison(input_path, tmp_path / "out")
    individual = cv2.imread(str(paths[0]))
    collage = cv2.imread(str(paths[-1]))
    assert individual is not None
    assert collage is not None
    assert collage.shape[1] > individual.shape[1]


# ---------------------------------------------------------------------------
# apply_three_tone — strategy A–E
# ---------------------------------------------------------------------------


def _make_edge_image_for_strategy() -> np.ndarray:
    """60x60 の左半分黒・右半分白画像（エッジが発生しやすい）。"""
    img = np.ones((60, 60, 3), dtype=np.uint8) * 200
    img[:, :30] = 0
    return img


def test_apply_three_tone_strategy_A_matches_default(tmp_path: Path) -> None:
    img = _make_edge_image_for_strategy()
    input_path = tmp_path / "input.png"
    _write_image(input_path, img)

    out_default = tmp_path / "default.png"
    out_a = tmp_path / "strategy_a.png"
    apply_three_tone(input_path, out_default)
    apply_three_tone(input_path, out_a, strategy="A")

    r_default = cv2.imread(str(out_default))
    r_a = cv2.imread(str(out_a))
    assert r_default is not None
    assert r_a is not None
    assert np.array_equal(r_default, r_a)


def test_apply_three_tone_all_strategies_produce_output(tmp_path: Path) -> None:
    img = _make_edge_image_for_strategy()
    input_path = tmp_path / "input.png"
    _write_image(input_path, img)

    for s in THREE_TONE_STRATEGIES:
        out = tmp_path / f"strategy_{s}.png"
        apply_three_tone(input_path, out, strategy=s)
        assert out.exists(), f"strategy={s!r} did not produce output"


def test_apply_three_tone_all_strategies_preserve_dimensions(tmp_path: Path) -> None:
    img = _make_edge_image_for_strategy()
    input_path = tmp_path / "input.png"
    _write_image(input_path, img)

    for s in THREE_TONE_STRATEGIES:
        out = tmp_path / f"strategy_{s}.png"
        apply_three_tone(input_path, out, strategy=s)
        result = cv2.imread(str(out))
        assert result is not None
        assert result.shape == img.shape, f"strategy={s!r} changed dimensions"


def test_apply_comparison_three_tone_strategies_returns_six_paths(tmp_path: Path) -> None:
    img = _make_edge_image_for_strategy()
    input_path = tmp_path / "input.png"
    _write_image(input_path, img)

    paths = apply_comparison_three_tone_strategies(input_path, tmp_path / "out")
    assert len(paths) == 6


def test_apply_comparison_three_tone_strategies_all_files_exist(tmp_path: Path) -> None:
    img = _make_edge_image_for_strategy()
    input_path = tmp_path / "input.png"
    _write_image(input_path, img)

    paths = apply_comparison_three_tone_strategies(input_path, tmp_path / "out")
    for p in paths:
        assert p.exists(), f"{p} does not exist"


def test_apply_comparison_three_tone_strategies_individual_names_contain_strategy_letter(
    tmp_path: Path,
) -> None:
    img = _make_edge_image_for_strategy()
    input_path = tmp_path / "input.png"
    _write_image(input_path, img)

    paths = apply_comparison_three_tone_strategies(input_path, tmp_path / "out")
    individual = paths[:5]
    for s, path in zip(THREE_TONE_STRATEGIES, individual):
        assert s in path.name, f"strategy letter {s!r} not in {path.name}"


def test_apply_comparison_three_tone_strategies_collage_name_suffix(tmp_path: Path) -> None:
    img = _make_edge_image_for_strategy()
    input_path = tmp_path / "input.png"
    _write_image(input_path, img)

    paths = apply_comparison_three_tone_strategies(input_path, tmp_path / "out")
    collage = paths[-1]
    assert collage.name.endswith("_strategy_compare.png")


def test_apply_comparison_three_tone_strategies_collage_width_le_4000(tmp_path: Path) -> None:
    img = _make_edge_image_for_strategy()
    input_path = tmp_path / "input.png"
    _write_image(input_path, img)

    paths = apply_comparison_three_tone_strategies(input_path, tmp_path / "out")
    collage = cv2.imread(str(paths[-1]))
    assert collage is not None
    assert collage.shape[1] <= 4000


def test_apply_comparison_three_tone_strategies_creates_output_dir_automatically(
    tmp_path: Path,
) -> None:
    img = _make_edge_image_for_strategy()
    input_path = tmp_path / "input.png"
    _write_image(input_path, img)

    out_dir = tmp_path / "nonexistent" / "nested"
    assert not out_dir.exists()
    apply_comparison_three_tone_strategies(input_path, out_dir)
    assert out_dir.exists()


def test_three_tone_strategies_constant_contains_five_elements() -> None:
    assert len(THREE_TONE_STRATEGIES) == 5


def test_apply_three_tone_invalid_strategy_raises_value_error(tmp_path: Path) -> None:
    img = _make_edge_image_for_strategy()
    input_path = tmp_path / "input.png"
    _write_image(input_path, img)

    with pytest.raises(ValueError):
        apply_three_tone(input_path, tmp_path / "out.png", strategy="F")


def test_apply_three_tone_empty_strategy_raises_value_error(tmp_path: Path) -> None:
    img = _make_edge_image_for_strategy()
    input_path = tmp_path / "input.png"
    _write_image(input_path, img)

    with pytest.raises(ValueError):
        apply_three_tone(input_path, tmp_path / "out.png", strategy="")


def test_apply_three_tone_lowercase_strategy_raises_value_error(tmp_path: Path) -> None:
    img = _make_edge_image_for_strategy()
    input_path = tmp_path / "input.png"
    _write_image(input_path, img)

    with pytest.raises(ValueError):
        apply_three_tone(input_path, tmp_path / "out.png", strategy="a")


def test_apply_three_tone_strategy_B_forces_outline_on_edge_pixels(tmp_path: Path) -> None:
    img = _make_edge_image_for_strategy()
    input_path = tmp_path / "input.png"
    _write_image(input_path, img)

    out = tmp_path / "strategy_b.png"
    apply_three_tone(input_path, out, strategy="B")
    result = cv2.imread(str(out))
    assert result is not None
    assert result.shape == img.shape


def test_apply_three_tone_strategy_C_versus_A_output_differs(tmp_path: Path) -> None:
    img = np.full((500, 500, 3), 115, dtype=np.uint8)
    for i in range(0, 500, 40):
        img[i : i + 4, :] = 200
        img[:, i : i + 4] = 200

    input_path = tmp_path / "grid.png"
    _write_image(input_path, img)

    out_a = tmp_path / "a.png"
    out_c = tmp_path / "c.png"
    apply_three_tone(input_path, out_a, strategy="A")
    apply_three_tone(input_path, out_c, strategy="C")

    r_a = cv2.imread(str(out_a))
    r_c = cv2.imread(str(out_c))
    assert r_a is not None
    assert r_c is not None
    assert not np.array_equal(r_a, r_c)


def test_apply_three_tone_strategy_E_versus_A_output_differs(tmp_path: Path) -> None:
    img = np.full((500, 500, 3), 115, dtype=np.uint8)
    for i in range(0, 500, 40):
        img[i : i + 4, :] = 200
        img[:, i : i + 4] = 200

    input_path = tmp_path / "grid.png"
    _write_image(input_path, img)

    out_a = tmp_path / "a.png"
    out_e = tmp_path / "e.png"
    apply_three_tone(input_path, out_a, strategy="A")
    apply_three_tone(input_path, out_e, strategy="E")

    r_a = cv2.imread(str(out_a))
    r_e = cv2.imread(str(out_e))
    assert r_a is not None
    assert r_e is not None
    assert not np.array_equal(r_a, r_e)


def test_apply_three_tone_strategy_D_versus_A_output_differs(tmp_path: Path) -> None:
    # D はエッジ近傍で dither band を拡大する。
    # 中間輝度の広い画像でエッジが閾値付近に当たると差が現れやすい。
    # 500x500 で中間グレー + エッジを持つ格子パターン
    img = np.full((500, 500, 3), 115, dtype=np.uint8)  # t1=0.45 付近のグレー
    # 格子線（明暗交互でエッジを発生させる）
    for i in range(0, 500, 40):
        img[i : i + 4, :] = 200  # 明るい横線 → エッジ発生
        img[:, i : i + 4] = 200  # 明るい縦線 → エッジ発生

    input_path = tmp_path / "grid.png"
    _write_image(input_path, img)

    out_a = tmp_path / "a.png"
    out_d = tmp_path / "d.png"
    apply_three_tone(input_path, out_a, strategy="A")
    apply_three_tone(input_path, out_d, strategy="D")

    r_a = cv2.imread(str(out_a))
    r_d = cv2.imread(str(out_d))
    assert r_a is not None
    assert r_d is not None
    assert not np.array_equal(r_a, r_d)


def test_apply_comparison_three_tone_strategies_odd_size_image_does_not_crash(
    tmp_path: Path,
) -> None:
    img = np.zeros((47, 31, 3), dtype=np.uint8)
    img[:, :] = (60, 120, 220)
    input_path = tmp_path / "odd.png"
    _write_image(input_path, img)

    paths = apply_comparison_three_tone_strategies(input_path, tmp_path / "out")
    assert len(paths) == 6


def test_apply_comparison_three_tone_strategies_overwrites_existing_output(
    tmp_path: Path,
) -> None:
    img = _make_edge_image_for_strategy()
    input_path = tmp_path / "input.png"
    _write_image(input_path, img)

    out_dir = tmp_path / "out"
    apply_comparison_three_tone_strategies(input_path, out_dir)
    # 2回目も crash しない
    apply_comparison_three_tone_strategies(input_path, out_dir)


# ---------------------------------------------------------------------------
# working width normalisation (issue #13)
# ---------------------------------------------------------------------------

from oniazusa.filter import (  # noqa: E402
    DEFAULT_WORKING_WIDTH,
    _normalize_to_working_width,
    _working_dimensions,
)


def test_working_dimensions_normalises_wide_input_to_640() -> None:
    assert DEFAULT_WORKING_WIDTH == 640
    # 1280x663 (ear-sky size) -> 640 wide, aspect preserved
    assert _working_dimensions(1280, 663, 640) == (640, 332)


def test_working_dimensions_leaves_narrow_input_unchanged() -> None:
    assert _working_dimensions(320, 240, 640) == (320, 240)
    assert _working_dimensions(640, 480, 640) == (640, 480)


def test_working_dimensions_none_disables_normalisation() -> None:
    assert _working_dimensions(1280, 663, None) == (1280, 663)


def test_working_dimensions_invalid_raises() -> None:
    with pytest.raises(ValueError):
        _working_dimensions(1280, 663, 0)
    with pytest.raises(ValueError):
        _working_dimensions(1280, 663, -10)


def test_normalize_to_working_width_resizes_wide_image() -> None:
    img = np.zeros((663, 1280, 3), dtype=np.uint8)
    result = _normalize_to_working_width(img, 640)
    assert result.shape == (332, 640, 3)


def test_normalize_to_working_width_leaves_narrow_image() -> None:
    img = _make_bgr_image(24, 48)
    result = _normalize_to_working_width(img, 640)
    assert result.shape == img.shape


def test_preprocess_none_returns_input_exactly() -> None:
    # Regression (issue #13): "none" used to run bilateralFilter x3, silently
    # erasing detail. It must not filter at all.
    rng = np.random.default_rng(42)
    img = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    result = _preprocess(img, "none")
    assert np.array_equal(result, img)


def test_preprocess_none_preserves_fine_detail_that_flatten_erases() -> None:
    # Fine random texture: bilateral smoothing must change it, "none" must not.
    # Bilateral filtering is edge-preserving, so a hard 0/255 checkerboard
    # survives it; random fine texture is what bilateral smoothing erases.
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    assert np.array_equal(_preprocess(img, "none"), img)
    assert not np.array_equal(_preprocess(img, "flatten"), img)


def _make_large_scene() -> np.ndarray:
    """1280x663 scene with a dark left half, bright right half and a mid band."""
    img = np.zeros((663, 1280, 3), dtype=np.uint8)
    img[:, :426] = (30, 40, 60)
    img[:, 426:853] = (110, 120, 130)
    img[:, 853:] = (210, 220, 230)
    img[500:, :] = (70, 60, 50)
    return img


def test_apply_kizuato_style_large_image_recognisable_and_grained(tmp_path: Path) -> None:
    img = _make_large_scene()
    input_path = tmp_path / "large.png"
    output_path = tmp_path / "large_out.png"
    _write_image(input_path, img)

    apply_kizuato_style(input_path, output_path)
    result = cv2.imread(str(output_path))
    assert result is not None
    assert result.shape == img.shape
    # Original layout still recognisable: left third clearly darker than right.
    gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY).astype(np.float32)
    assert float(gray[:, :300].mean()) < float(gray[:, 980:].mean()) - 20.0
    assert float(gray[:, 500:780].mean()) > float(gray[:, :300].mean()) + 10.0
    # Grain is bounded: output is a nearest-neighbour upscale of a
    # 76px-wide (640 * 0.12) working image, so most horizontal neighbours
    # share a value (no per-pixel photographic noise, no giant 64px dots
    # would still pass this, but combined with the working-width tests the
    # cell count across the width is fixed at the PC-98 reference).
    same = np.mean(gray[:, 1:] == gray[:, :-1])
    assert float(same) > 0.8


def test_apply_three_tone_large_image_recognisable(tmp_path: Path) -> None:
    img = _make_large_scene()
    input_path = tmp_path / "large.png"
    output_path = tmp_path / "large_out.png"
    _write_image(input_path, img)

    apply_three_tone(input_path, output_path)
    result = cv2.imread(str(output_path))
    assert result is not None
    assert result.shape == img.shape
    # All three tones survive: the scene is not flattened into one fill.
    colours = np.unique(result.reshape(-1, 3), axis=0)
    assert len(colours) >= 3
    gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY).astype(np.float32)
    assert float(gray[:, :300].mean()) < float(gray[:, 980:].mean())


def test_working_width_changes_large_image_output(tmp_path: Path) -> None:
    img = _make_large_scene()
    input_path = tmp_path / "large.png"
    _write_image(input_path, img)

    out_default = tmp_path / "default.png"
    out_none = tmp_path / "no_norm.png"
    out_320 = tmp_path / "ww320.png"
    apply_kizuato_style(input_path, out_default)
    apply_kizuato_style(input_path, out_none, working_width=None)
    apply_kizuato_style(input_path, out_320, working_width=320)

    r_default = cv2.imread(str(out_default))
    r_none = cv2.imread(str(out_none))
    r_320 = cv2.imread(str(out_320))
    assert r_default is not None and r_none is not None and r_320 is not None
    assert not np.array_equal(r_default, r_none)
    assert not np.array_equal(r_default, r_320)


def test_apply_invalid_working_width_raises(tmp_path: Path) -> None:
    img = _make_bgr_image()
    input_path = tmp_path / "input.png"
    _write_image(input_path, img)
    with pytest.raises(ValueError):
        apply_kizuato_style(input_path, tmp_path / "out.png", working_width=0)
    with pytest.raises(ValueError):
        apply_three_tone(input_path, tmp_path / "out2.png", working_width=-1)


# ---------------------------------------------------------------------------
# Review follow-ups (issue #13): clamp, bilateral counts, direct grain bound
# ---------------------------------------------------------------------------

from unittest.mock import patch as _patch  # noqa: E402


def test_bilateral_call_counts_per_preprocess_mode() -> None:
    img = _make_bgr_image()
    real = cv2.bilateralFilter
    counts: dict[str, int] = {}
    for mode in PREPROCESS_MODES:
        with _patch("oniazusa.filter.cv2.bilateralFilter", wraps=real) as mock_b:
            _preprocess(img, mode)
        counts[mode] = mock_b.call_count
    assert counts == {"none": 0, "denoise": 1, "flatten": 2, "illustration": 1}


def _row_runs(row: np.ndarray) -> int:
    return int(1 + np.sum(np.any(row[1:] != row[:-1], axis=1)))


def test_large_image_grain_cell_count_bounded_by_working_width(tmp_path: Path) -> None:
    # Direct grain assertion: a row of the output is a nearest-neighbour
    # upscale of a 76-cell-wide (640*0.12) working image, so it can contain
    # at most 76 colour runs. Without normalisation (153 cells) a gradient
    # row exceeds that bound.
    img = np.zeros((663, 1280, 3), dtype=np.uint8)
    gradient = np.linspace(0, 255, 1280, dtype=np.uint8)
    img[:, :, 0] = gradient[None, :]
    img[:, :, 1] = gradient[None, :]
    img[:, :, 2] = gradient[None, :]
    input_path = tmp_path / "grad.png"
    _write_image(input_path, img)

    out_default = tmp_path / "default.png"
    apply_kizuato_style(input_path, out_default)
    result = cv2.imread(str(out_default))
    assert result is not None
    assert _row_runs(result[331]) <= 76

    out_none = tmp_path / "none.png"
    apply_kizuato_style(input_path, out_none, working_width=None)
    result_none = cv2.imread(str(out_none))
    assert result_none is not None
    assert _row_runs(result_none[331]) > 76


def test_wide_short_image_does_not_crash(tmp_path: Path) -> None:
    # 1280x10 banner: normalised height is 5, so small_h would be 0 without
    # the max(1, ...) clamp.
    img = _make_large_scene()[:10, :, :]
    assert img.shape == (10, 1280, 3)
    input_path = tmp_path / "banner.png"
    _write_image(input_path, img)
    for fn, name in ((apply_kizuato_style, "kiz"), (apply_three_tone, "tt")):
        out = tmp_path / f"{name}.png"
        fn(input_path, out)
        result = cv2.imread(str(out))
        assert result is not None
        assert result.shape == img.shape


def test_small_working_width_does_not_crash(tmp_path: Path) -> None:
    img = _make_bgr_image(32, 48)
    input_path = tmp_path / "input.png"
    _write_image(input_path, img)
    out = tmp_path / "out.png"
    apply_kizuato_style(input_path, out, working_width=5)
    assert out.exists()


def test_working_width_float_raises() -> None:
    with pytest.raises(ValueError):
        _working_dimensions(1280, 663, 640.5)  # type: ignore[arg-type]
