import numpy as np

from utils.grouped_split import group_key, is_augmented, split_indices


def test_copies_share_a_group():
    original = group_key("7.6_10_dig7_20220523-020219.jpg")
    assert group_key("7.6_10_dig7_20220523-020219_000_aug_8.0_conf_0.438.jpg") == original
    assert group_key("8.0_10_dig7_20220523-020219_mixup_0004.jpg") == original
    assert group_key("0.3_6.4_1756994103_err_corr.jpg") == group_key("6.0_1756994103.jpg")
    assert group_key("1.0_742bd222_000_aug_sh.jpg") == group_key("1.0_742bd222.jpg")
    assert group_key("3.0_dryad6_train1126_w1.jpg") == group_key("0.0_dryad6_train1126_w0.jpg")
    assert group_key("5.0_ufpr_train-0_1089_w3.jpg") == "ufpr_train-0_1089"
    # public_meters: pub = photos that belong together, p = one photo, w = wheel
    assert group_key("3.0_pub00012_p00034_w1.png") == group_key("7.0_pub00012_p00035_w10_000_aug.jpg") == "pub00012"
    assert group_key("3.0_pub00012_p00034_w1.png") != group_key("3.0_pub00013_p00036_w1.png")
    assert is_augmented("a_000_aug_cj.jpg") and is_augmented("a_mixup_1.jpg")
    assert not is_augmented("3.0_scut_00002_w1.jpg")


def test_nothing_crosses_sides():
    originals = 500
    groups, augmented, images = [], [], []
    for g in range(originals):
        pixel = np.full((2, 2), 0, np.int32) + g
        for row_is_augmented, image in ((False, pixel), (False, pixel), (True, pixel + 10_000)):
            groups.append(f"g{g}")
            augmented.append(row_is_augmented)
            images.append(image)
    groups += ["other-name"]            # same pixels as g0 under another name
    augmented += [False]
    images += [np.zeros((2, 2), np.int32)]
    train, val, test = split_indices(np.array(images), groups, augmented, val_fraction=0.2)

    names = np.array(groups)
    names[names == "other-name"] = "g0"
    assert not set(names[train]) & set(names[val])
    assert not set(names[train]) & set(names[test])
    assert not set(names[val]) & set(names[test])
    for held_out in (val, test):
        assert not np.array(augmented)[held_out].any()
        assert len(set(names[held_out])) == len(held_out)      # each original once
    assert 0.15 < len(test) / originals < 0.25


def test_single_digit_and_tenth_prefixes_name_the_same_original():
    assert group_key("4_digit5_crop.jpg") == group_key("4.0_digit5_crop.jpg") == "digit5_crop"
    assert group_key("10_dig7_a.jpg") == "10_dig7_a"   # two digits are not a label
