import argparse
from pathlib import Path
import hashlib
import pandas as pd
from core import decode, LABELS

import json
from prepare import audit
from validate import compare
from core import validate_meta


def fingerprint(df):
    return hashlib.sha256(df.to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["audit","fit","freeze","test"])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--run", default="baseline")
    parser.add_argument("--threshold", type=float, choices=[.5,.6,.7,.8], required=False)
    parser.add_argument("--manifest", type=Path, help="New CSV path for audit only")
    args = parser.parse_args()
    if args.manifest and (args.action != "audit" or args.manifest.suffix.lower() != ".csv"):
        parser.error("--manifest requires audit and a .csv filename.")
    if not args.run.isidentifier() or args.epochs < 1:
        parser.error("Choose an identifier for --run and positive epochs.")
    run = Path("runs", args.run)
    target = run / "shelf.keras"
    locked = run / "metadata.json"
    if args.action == "test" and (not locked.exists() or (run / "test.csv").exists()):
        parser.error("Freeze before testing. Each run can be evaluated once.")
    if args.action == "fit" and run.exists():
        parser.error("Run already exists. Choose a new --run name.")
    if args.action == "freeze" and locked.exists():
        parser.error("This run is already frozen.")
    try:
        df = audit(args.manifest)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.action == "audit":
        return
    if args.action == "fit":
        run.mkdir(parents=True, exist_ok=False)
        df.to_csv(run / "manifest.csv", index=False)
        (run / "dataset.txt").write_text(fingerprint(df))
    else:
        if not target.is_file() or (run / "dataset.txt").read_text() != fingerprint(df):
            parser.error("Fit this run first and keep its dataset unchanged.")
        if args.action == "freeze":
            if args.threshold is None or not (run / "cutoffs.csv").exists():
                parser.error("Review cutoffs.csv and supply --threshold.")
            meta = dict(fruits=sorted(df.fruit.unique()), labels=LABELS, threshold=args.threshold,
                        digest=hashlib.sha256(target.read_bytes()).hexdigest())
            with locked.open("x") as f:
                json.dump(meta, f, indent=2)
            return
        meta = validate_meta(json.loads(locked.read_text()))
        if meta["digest"] != hashlib.sha256(target.read_bytes()).hexdigest():
            parser.error("Model changed since freeze.")
    import tensorflow as tf
    from tensorflow import keras as k
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k.utils.set_random_seed(42)
    def dataset(split):
        part = df[df.split==split]
        def samples():
            for row in part.itertuples():
                yield decode(Path(row.path).read_bytes()), row.label
        ds = tf.data.Dataset.from_generator(samples,output_signature=(
            tf.TensorSpec((224,224,3),tf.uint8),tf.TensorSpec((),tf.int32)))
        ds = ds.apply(tf.data.experimental.assert_cardinality(len(part)))
        if split=="train":
            ds = ds.shuffle(min(512,len(part)),seed=42)
        return ds.batch(16).prefetch(1)
    if args.action=="fit":
        base = k.applications.MobileNetV2(input_shape=(224,224,3),include_top=False,weights="imagenet")
        base.trainable = False
        L = k.layers
        inputs = k.Input((224,224,3))
        x = L.RandomFlip("horizontal")(inputs)
        x = L.RandomRotation(0.04)(x)
        x = base(L.Rescaling(1/127.5, offset=-1)(x), training=False)
        x = L.Dropout(.25)(L.GlobalAveragePooling2D()(x))
        model = k.Model(inputs,L.Dense(3,activation="softmax")(x))
        model.compile(k.optimizers.Adam(.001),"sparse_categorical_crossentropy",metrics=["accuracy"])
        h = model.fit(dataset("train"),validation_data=dataset("val"),epochs=args.epochs,
                      callbacks=[k.callbacks.EarlyStopping(patience=3,restore_best_weights=True)])
        model.save(target)
        log = pd.DataFrame(h.history)
        log.to_csv(run / "history.csv", index=False)
        fig, axes = plt.subplots(1,2,figsize=(10,4))
        for ax, measure in zip(axes,["accuracy","loss"]):
            log[[measure,"val_"+measure]].plot(ax=ax,xlabel="Epoch index")
            single = log[[measure, "val_"+measure]].plot(xlabel="Epoch index")
            single.figure.savefig(run / (measure+".png"), bbox_inches="tight")
            plt.close(single.figure)
        fig.tight_layout()
        fig.savefig(run / "learning.png")
        val = df[df.split=="val"].copy()
        val[LABELS] = model.predict(dataset("val"))
        val.to_csv(run / "validation.csv",index=False)
        compare(val).to_csv(run / "cutoffs.csv", index=False, na_rep="N/A")
    else:
        from sklearn.metrics import classification_report, ConfusionMatrixDisplay
        model = k.models.load_model(target,compile=False)
        y = df[df.split=="test"].label.to_numpy()
        pred = model.predict(dataset("test")).argmax(axis=1)
        report = pd.DataFrame(classification_report(y,pred,target_names=LABELS,output_dict=True,zero_division=0)).T
        print(report)

        ConfusionMatrixDisplay.from_predictions(y,pred,display_labels=LABELS,cmap="Greens")
        plt.tight_layout()
        with (run / "confusion.png").open("xb") as out:
            plt.savefig(out, format="png", bbox_inches="tight")
        report.to_csv(run / "test.csv", index_label="class", mode="x")
if __name__=="__main__":
    main()
