"""Run one discovery module of sutra/experiments/ on one slice, as the jobs identity (jobs/research.py)."""

from .research import main as run


def main():
    run("discovery")


if __name__ == "__main__":
    main()
