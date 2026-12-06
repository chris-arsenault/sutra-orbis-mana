"""Run one evaluation module of sutra/experiments/ against a discovery run, as the evaluation identity,
the only one that reads or writes evaluation.judgments (jobs/research.py)."""

from .research import main as run


def main():
    run("evaluation")


if __name__ == "__main__":
    main()
