"""Fixed CAVE train/test split. Test scenes are held out from all training and fitting."""

TEST_SCENES = [
    "balloons",
    "chart_and_stuffed_toy",
    "face",
    "fake_and_real_peppers",
    "flowers",
    "oil_painting",
    "superballs",
    "thread_spools",
]


def train_scenes(all_scenes: list[str]) -> list[str]:
    return [s for s in all_scenes if s not in TEST_SCENES]
