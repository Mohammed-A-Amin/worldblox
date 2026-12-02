"""Run two strictly camera-disjoint folds on a photographed elevation."""

from experiment import HERE, OUT, SELECTION, read, run, write_json

if __name__ == "__main__":
    detections = {
        **read(OUT / "new-anchor-boxes.json"),
        **read(OUT / "coverage-boxes.json"),
    }
    areas = {
        **read(SELECTION / "evaluation-areas.json"),
        **read(HERE / "reserved-labels.json"),
    }
    results = {}
    for tag in ("anchor307", "anchor308"):
        split = read(HERE / (tag + "-split.json"))
        names, evaluation = split["construction"], split["evaluation_image"]
        if evaluation in names or len(set(names)) != 3:
            raise ValueError(
                "Folds must have three different construction views disjoint from the audit view"
            )
        write_json(OUT / (tag + "-boxes.json"), {k: detections[k] for k in names})
        selection = {
            "sources": {tag: names},
            "query": evaluation,
            "reserved": evaluation,
        }
        results[tag] = run(tag, selection, areas, views=[evaluation])
    write_json(HERE / "anchor-results.json", results)
