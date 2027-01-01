"""Train and use a small binary land-cover CNN on local images."""
import argparse
import json
import random
from pathlib import Path

CLASSES = ("class_0_non_agri", "class_1_agri")
EXTENSIONS = {".jpg", ".jpeg", ".png"}

def split_files(root, seed=42):
    groups = [[], [], []]
    rng = random.Random(seed)
    for label, name in enumerate(CLASSES):
        files = sorted(p for p in (root / name).iterdir() if p.suffix.lower() in EXTENSIONS)
        if len(files) < 10:
            raise ValueError(f"{name} needs at least 10 images")
        rng.shuffle(files)
        a, b = int(len(files) * 0.7), int(len(files) * 0.85)
        for group, part in zip(groups, (files[:a], files[a:b], files[b:])):
            group.extend((p, label) for p in part)
    return groups

def load(group):
    import numpy as np
    from PIL import Image
    x = []
    for path, _ in group:
        with Image.open(path) as im:
            x.append(np.asarray(im.convert("RGB").resize((64, 64)), dtype=np.uint8))
    return np.stack(x), np.array([label for _, label in group])

def make_model(tf):
    L = tf.keras.layers
    model = tf.keras.Sequential([
        L.Input((64, 64, 3)), L.Rescaling(1.0 / 255),
        L.Conv2D(16, 3, activation="relu"), L.MaxPooling2D(),
        L.Conv2D(32, 3, activation="relu"), L.MaxPooling2D(),
        L.Conv2D(64, 3, activation="relu"), L.GlobalAveragePooling2D(),
        L.Dense(1, activation="sigmoid")])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model

def train(args):
    import numpy as np
    import tensorflow as tf
    tf.keras.utils.set_random_seed(args.seed)
    training, validation, test = split_files(args.data, args.seed)
    x, y = load(training)
    vx, vy = load(validation)
    model = make_model(tf)
    model.fit(x, y, validation_data=(vx, vy), epochs=args.epochs, batch_size=32)
    tx, ty = load(test)
    probabilities = model.predict(tx, verbose=0).reshape(-1)
    predicted = (probabilities >= 0.5).astype(int)
    print("Test accuracy:", float(np.mean(predicted == ty)))
    for actual in (0, 1):
        print("actual", CLASSES[actual], "predicted 0/1:", [int(np.sum((ty == actual) & (predicted == p))) for p in (0, 1)])
    model.save(args.model)

def predict(args):
    import tensorflow as tf
    model = tf.keras.models.load_model(args.model)
    x, _ = load([(Path(args.image), 0)])
    score = float(model.predict(x, verbose=0)[0, 0])
    print(f"{CLASSES[int(score >= 0.5)]} (class 1 score: {score:.4f})")

def main():
    parser = argparse.ArgumentParser(description="Binary satellite image classifier")
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, required=True)
    t.add_argument("--model", default="model.keras")
    t.add_argument("--epochs", type=int, default=5)
    t.add_argument("--seed", type=int, default=42)
    p = sub.add_parser("predict")
    p.add_argument("--model", required=True)
    p.add_argument("--image", required=True)
    args = parser.parse_args()
    if args.command == "train":
        train(args)
    else:
        predict(args)

if __name__ == "__main__":
    main()
