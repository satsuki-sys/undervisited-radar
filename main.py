import json
import sys


def main():
    # Starter stub — the recorded build replaces this in full.
    case = sys.argv[1] if len(sys.argv) > 1 else "ex1"
    with open(f"/input/{case}.in") as f:
        json.load(f)
    with open(f"/output/{case}.out", "w") as f:
        json.dump({"ranked": []}, f)


if __name__ == "__main__":
    main()
