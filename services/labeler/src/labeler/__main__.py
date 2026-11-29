"""Entry point: `python -m labeler`."""

from revert_core.config import get_settings
from revert_core.logging import configure_logging, get_logger

log = get_logger("labeler")


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    log.info("labeler starting (env=%s); not implemented yet", settings.env)


if __name__ == "__main__":
    main()
