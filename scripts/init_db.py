from alembic import command
from alembic.config import Config
from scripts._common import ROOT

def main() -> None:
    command.upgrade(Config(ROOT / "alembic.ini"), "head")

if __name__ == "__main__":
    main()
