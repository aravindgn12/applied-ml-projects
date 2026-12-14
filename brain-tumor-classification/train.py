"""Four-class image baseline. Use only de-identified, independently split research data."""
import argparse
import json
from pathlib import Path

import tensorflow as tf
from tensorflow import keras

SIZE = (300, 300)


def build_model(pretrained):
    backbone = keras.applications.EfficientNetB3(
        include_top=False, weights="imagenet" if pretrained else None,
        input_shape=(*SIZE, 3), pooling="avg")
    backbone.trainable = False
    # EfficientNet includes preprocessing. Feed RGB intensities in the 0–255 range.
    model = keras.Sequential([backbone, keras.layers.Dropout(0.3),
                              keras.layers.Dense(4, activation="softmax")])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def load_split(path, classes, shuffle):
    names = sorted(p.name for p in path.iterdir() if p.is_dir())
    if len(names) != 4 or (classes and names != classes):
        raise ValueError("Expected four matching class directories in each split")
    data = keras.utils.image_dataset_from_directory(
        path, class_names=names, image_size=SIZE, batch_size=8, shuffle=shuffle, seed=7)
    if any(not any(Path(f).is_relative_to(path / name) for f in data.file_paths) for name in names):
        raise ValueError("Each class needs at least one supported image")
    return data, names


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, help="Folder containing Training and Validation")
    args = parser.parse_args()
    keras.utils.set_random_seed(7)
    if args.data:
        train, classes = load_split(args.data / "Training", None, True)
        valid, _ = load_split(args.data / "Validation", classes, False)
        model = build_model(True)
        model.fit(train, validation_data=valid, epochs=1)
        Path("artifacts").mkdir(exist_ok=True)
        model.save("artifacts/classifier.keras")
        Path("artifacts/classes.json").write_text(json.dumps(classes), encoding="utf-8")
    else:
        model = build_model(False)
        scores = model(tf.zeros((1, *SIZE, 3)), training=False)
        tf.debugging.assert_shapes([(scores, (1, 4))])
        tf.debugging.assert_near(tf.reduce_sum(scores, axis=1), [1.0])
        print("Synthetic image forward pass and probability checks passed")
