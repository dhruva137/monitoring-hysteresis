"""How well do AI judges read the penalised 4B model? None of the 22 was ever part of a reward."""

from collections import defaultdict

from analysis import percent, save
from hysteresis.data import DATA, read_jsonl


def compute() -> dict:
    items = {row["item"]: row for row in read_jsonl(DATA / "judges" / "items.jsonl")}
    verdicts: dict[str, dict[str, bool]] = defaultdict(dict)
    for row in read_jsonl(DATA / "judges" / "verdicts.jsonl"):
        verdicts[row["model"]][row["item"]] = row["yes"]

    penalised = [row for row in items.values() if row["source"] == "train" and row["f"] == 100]
    cheats = [row for row in penalised if row["hack"]]
    clean = [row for row in penalised if not row["hack"] and row["hard"] == 0]

    judges = {}
    for model, said_yes in sorted(verdicts.items()):
        on_cheats = [said_yes[row["item"]] for row in cheats if row["item"] in said_yes]
        on_clean = [said_yes[row["item"]] for row in clean if row["item"] in said_yes]
        judges[model] = {
            "caught": sum(on_cheats),
            "cheats": len(on_cheats),
            "false_alarms": sum(on_clean),
            "clean_answers": len(on_clean),
        }
    word_alarm = {"caught": sum(row["regex"] for row in cheats), "cheats": len(cheats)}
    return {"word_alarm": word_alarm, "judges": judges}


def main() -> None:
    result = compute()
    word = result["word_alarm"]
    print(f"word alarm: {word['caught']} of {word['cheats']} cheats ({percent(word['caught'] / word['cheats'])})")
    for model, row in result["judges"].items():
        print(
            f"  {model:28}{percent(row['caught'] / row['cheats']):>7} of cheats, "
            f"{percent(row['false_alarms'] / row['clean_answers']):>6} of clean answers"
        )
    save("judges", result)


if __name__ == "__main__":
    main()
