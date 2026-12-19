__version__ = "1.0.0"

# Name of the matching algorithm written into every association file.
ALGORITHM_NAME = "gvhmr-rot-pose-hungarian"

# Bumped (with the major version) whenever the algorithm can give a different matching on the same
# inputs; files of another major version live in another folder and are never overwritten.
ALGORITHM_MAJOR = int(__version__.split(".")[0])

# Layout of the association files.
SCHEMA = "track-association/1"
