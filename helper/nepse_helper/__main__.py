import sys

from . import Stop


def main():
    if "--every-day" in sys.argv:  # started by the computer, only after the person turned it on
        from . import daily
        try:
            daily.run()
            return 0
        except (Stop, OSError):  # for example a locked password store. The next hour tries again
            return 1
    try:
        from . import app_window
        if not app_window.run("--from-terminal" in sys.argv):  # no Chrome or Edge, or it does not listen
            from .window import run
            run()
        return 0
    except ImportError as why:
        text = "The helper cannot start here: %s. On a Mac or Windows, the Python from python.org has what it needs." % why
    except Stop as stop:
        text = "The helper cannot start. %s" % stop
    except Exception as error:  # only the kind is shown: its text could hold something private
        text = "The helper cannot start or had to end: an error it does not know (%s)." % type(error).__name__
    try:
        from .system import here
        here.tell(text)
    except ImportError:
        print(text)
    return 1


if __name__ == "__main__":
    sys.exit(main())
